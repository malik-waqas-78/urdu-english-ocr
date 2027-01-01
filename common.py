import math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from bidi import get_display
from easyocr.recognition import NormalizePAD

IMG_H = 64
import os
DEVICE = os.environ.get('DEV') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
# A Mac GPU shares the machine's memory and gets only part of it: on an 8 GB Mac the detector does not fit there at
# full size, so on 'mps' it runs on the CPU at a smaller canvas, and the recogniser reads in smaller batches.
CANVAS = int(os.environ.get('CANVAS') or (1600 if DEVICE == 'mps' else 2560))
BATCH_BUDGET = 8000 if DEVICE == 'mps' else 25600


def load_reader():
    import easyocr
    reader = easyocr.Reader(['ur', 'en'], gpu=DEVICE != 'cpu', verbose=False, quantize=False)
    if DEVICE == 'mps':
        reader.detector = reader.detector.to('cpu')
        reader.device = 'cpu'
    return reader


def line_crops(reader, img, canvas_size=None):
    """Text lines found by EasyOCR's detector, as grayscale crops with their [x0, x1, y0, y1] boxes.
    canvas_size caps the longest side the detector sees; crops are still cut from the full-size image."""
    crops, boxes = [], []
    for x0, x1, y0, y1 in reader.detect(img, canvas_size=canvas_size or CANVAS)[0][0]:
        c = img[max(0, y0):y1, max(0, x0):x1]
        if c.size and c.shape[0] >= 10 and c.shape[1] >= 10:
            crops.append(c)
            boxes.append([int(x0), int(x1), int(y0), int(y1)])
    return crops, boxes


def bucket(w):
    """A few fixed widths, so the GPU reuses compiled kernels instead of compiling one per batch."""
    for b in (192, 384, 640, 960, 1280):
        if w <= b:
            return b
    return 1600


def to_tensor(crops, max_w=1600):
    """Same resize and padding EasyOCR uses at inference: height 64, keep ratio, pad right."""
    ims = []
    for c in crops:
        h, w = c.shape[:2]
        ims.append((c, min(max_w, max(IMG_H, math.ceil(IMG_H * w / h)))))
    width = bucket(max(w for _, w in ims))
    pad = NormalizePAD((1, IMG_H, width))
    return torch.stack([pad(Image.fromarray(c, 'L').resize((w, IMG_H), Image.BICUBIC)) for c, w in ims])


def raw_model(reader):
    m = reader.recognizer
    return m.module if hasattr(m, 'module') else m


def width_of(c):
    h, w = c.shape[:2]
    return bucket(min(1600, max(IMG_H, math.ceil(IMG_H * w / h))))


def batches(crops, budget=BATCH_BUDGET):
    """Group crops of the same padded width; cap batch*width so the 8 GB Mac does not swap."""
    groups = {}
    for i, c in enumerate(crops):
        groups.setdefault(width_of(c), []).append(i)
    for w, idx in sorted(groups.items()):
        n = max(2, budget // w)
        for s in range(0, len(idx), n):
            yield idx[s:s + n]


def decode(ind, chars):
    out, prev = [], 0
    for k in ind:
        if k != prev and k != 0:
            out.append(chars[k])
        prev = k
    return ''.join(out)


def features(model, x):
    f = model.FeatureExtraction(x)
    return model.AdaptiveAvgPool(f.permute(0, 3, 1, 2)).squeeze(3)


def head(model, f):
    return model.Prediction(model.SequenceModeling(f).contiguous())


@torch.no_grad()
def predict(model, chars, crops, save_feats=None):
    """Greedy CTC reading of each crop in reading order. chars[0] is the CTC blank."""
    model.eval()
    res = {}
    for idx in batches(crops):
        if DEVICE == 'mps':
            torch.mps.empty_cache()
        x = to_tensor([crops[i] for i in idx]).to(DEVICE)
        f = features(model, x)
        p = F.softmax(head(model, f), 2)
        conf, ind = p.max(2)
        conf, ind = conf.cpu(), ind.cpu().numpy()
        if save_feats:
            fh = f.half().cpu().numpy()
        for k, i in enumerate(idx):
            keep = ind[k] != 0
            c = conf[k][keep].mean().item() if keep.any() else 0.0
            res[i] = (get_display(decode(ind[k], chars)), c)
            if save_feats:
                np.save(save_feats[i], fh[k])
    return [res[i] for i in range(len(crops))]


@torch.no_grad()
def read_features(model, chars, feats, batch=96):
    """Greedy reading from cached CNN features (arrays of shape [T, 512]); runs only the BiLSTM and output layer."""
    model.eval()
    groups, out = {}, [None] * len(feats)
    for i, f in enumerate(feats):
        groups.setdefault(f.shape[0], []).append(i)
    for idx in groups.values():
        for s in range(0, len(idx), batch):
            part = idx[s:s + batch]
            x = torch.stack([torch.from_numpy(np.asarray(feats[i], dtype=np.float32)) for i in part]).to(DEVICE)
            for i, k in zip(part, head(model, x).argmax(2).cpu().numpy()):
                out[i] = get_display(decode(k, chars))
    return out


def model_chars(reader):
    return ['[blank]'] + list(reader.character)


def visual(label):
    """CTC target order: the model emits characters left to right across the pixels."""
    return get_display(label)


def load_finetuned(path):
    """EasyOCR's recogniser with the tensors saved by export.py put back in. Returns (reader, model, chars)."""
    import torch.nn as nn
    reader = load_reader()
    model = raw_model(reader).float()
    ckpt = torch.load(path, map_location='cpu')
    chars = ckpt['chars']
    model.Prediction = nn.Linear(model.Prediction.in_features, len(chars))
    state = model.state_dict()
    unknown = set(ckpt['delta']) - set(state)
    if unknown or not {'Prediction.weight', 'Prediction.bias'} <= set(ckpt['delta']):
        raise ValueError(f'{path} does not match the arabic_g1 recogniser: {sorted(unknown)[:5]}')
    state.update({k: v.float() if v.is_floating_point() else v for k, v in ckpt['delta'].items()})
    model.load_state_dict(state)
    return reader, model.to(DEVICE).eval(), chars
