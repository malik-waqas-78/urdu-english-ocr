"""Stage B: start from stage A, also fine-tune EasyOCR's last ResNet block, training from line crops
re-cut from the page with light augmentation.

    python train_b.py [epochs] [data_dir] [pairs.json]

Progress is saved to data_dir/stage_b_ckpt.pt every CKPT_EVERY steps; a restarted run resumes from it.
CNN_LR and HEAD_LR (env) set the peak learning rates. EVAL_LINES (env) caps the labelled test lines read per
subject: reading crops through the whole CNN is slow on CPU. Test readings of the earlier models come from
data_dir/stage_a_test.json."""
import glob, json, math, os, random, sys, time
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bidi import get_display
from common import DEVICE, load_reader, raw_model, decode, head, to_tensor, visual, width_of
from labels import MIN_SCORE, cer, clean, page_lines

EPOCHS = float(sys.argv[1]) if len(sys.argv) > 1 else 1  # may be fractional, to fit a time budget
DATA = sys.argv[2] if len(sys.argv) > 2 else 'data'
PAIRS_FILE = sys.argv[3] if len(sys.argv) > 3 else 'pairs.json'
CNN_LR = float(os.environ.get('CNN_LR', 3e-4))
HEAD_LR = float(os.environ.get('HEAD_LR', 1e-4))
EVAL_LINES = int(os.environ.get('EVAL_LINES', 2500))
CKPT_EVERY = int(os.environ.get('CKPT_EVERY', 100))
BUDGET = 9600  # batch size * padded width per training step
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# ResNet_FeatureExtractor.forward split in two: a frozen stem and the block we train.
STEM = ['conv0_1', 'bn0_1', 'relu', 'conv0_2', 'bn0_2', 'relu', 'maxpool1', 'layer1', 'conv1', 'bn1', 'relu',
        'maxpool2', 'layer2', 'conv2', 'bn2', 'relu', 'maxpool3', 'layer3', 'conv3', 'bn3', 'relu']
TAIL = ['layer4', 'conv4_1', 'bn4_1', 'relu', 'conv4_2', 'bn4_2', 'relu']

ckpt = torch.load(f'{DATA}/stage_a.pt')
chars = ckpt['chars']
idx = {c: i for i, c in enumerate(chars)}
reader = load_reader()
model = raw_model(reader).float().to(DEVICE)
fe = model.FeatureExtraction.ConvNet
PAIRS = json.load(open(PAIRS_FILE))
pages = {p['key']: page_lines(p['text']) for p in PAIRS}
PAGE_IMAGES = {p['key']: p['image'] for p in PAIRS}


def run(names, x):
    for n in names:
        x = getattr(fe, n)(x)
    return x


def seq_features(x):
    with torch.no_grad():
        x = run(STEM, x)
    x = run(TAIL, x)
    return model.AdaptiveAvgPool(x.permute(0, 3, 1, 2)).squeeze(3)


rows = [json.loads(l) for f in sorted(glob.glob(f'{DATA}/meta*.jsonl')) for l in open(f)]
for r in rows:
    r.setdefault('subject', 'physics')
    if r['label']:
        r['label'] = clean(r['label'])
train = [r for r in rows if r['split'] == 'train' and r['label'] and r['score'] >= MIN_SCORE
         and len(r['label']) >= 2 and all(c in idx for c in r['label'])]
earlier = {e['img']: e for e in json.load(open(f'{DATA}/stage_a_test.json'))}
test = []
for subject in sorted({r['subject'] for r in rows}):
    items = [r for r in rows if r['split'] == 'test' and r['subject'] == subject and earlier.get(r['img'], {}).get('label')]
    test += random.Random(2).sample(items, min(EVAL_LINES, len(items)))
EARLIER = {'before': 'before', 'physics_only': 'physics_only', 'stage_a': 'after', 'stage_a_tuned': 'tuned'}
compare = {name: {r['img']: earlier[r['img']][k] for r in test} for name, k in EARLIER.items()
           if all(k in earlier[r['img']] for r in test)}
print(f'train lines {len(train)}, test lines {len(test)} {dict(Counter(r["subject"] for r in test))}', flush=True)


@torch.no_grad()
def read_crops(items, budget=25600):
    model.eval()
    out = {}
    for batch in batched(items, lambda r: width_of(crop_of(r)), budget):
        x = to_tensor([crop_of(r) for r in batch]).to(DEVICE)
        ind = head(model, seq_features(x)).argmax(2).cpu().numpy()
        for r, k in zip(batch, ind):
            out[r['img']] = get_display(decode(k, chars))
    return out


def batched(items, width, budget, rng=random):
    groups = {}
    for r in items:
        groups.setdefault(width(r), []).append(r)
    out = []
    for w, g in groups.items():
        rng.shuffle(g)
        n = max(2, budget // w)
        out += [g[s:s + n] for s in range(0, len(g), n)]
    rng.shuffle(out)
    return out


crop_cache, page_cache = {}, {}


def crop_of(r):
    if r['img'] not in crop_cache:
        crop_cache[r['img']] = cv2.imread(r['img'], cv2.IMREAD_GRAYSCALE)
    return crop_cache[r['img']]


def page_of(r):
    if r['key'] not in page_cache:
        page_cache[r['key']] = cv2.imread(PAGE_IMAGES[r['key']], cv2.IMREAD_GRAYSCALE)
    return page_cache[r['key']]


def augment(r):
    """Re-cut the line with a jittered box (as a different detection would), then a small rotation,
    width scale, contrast/brightness change and occasional blur."""
    page = page_of(r)
    x0, x1, y0, y1 = r['box']
    h = y1 - y0
    dy = max(1, round(0.12 * h))
    y0 = max(0, y0 + random.randint(-dy, dy // 2))
    y1 = min(page.shape[0], y1 + random.randint(-dy // 2, dy))
    x0 = max(0, x0 - random.randint(0, 4))
    x1 = min(page.shape[1], x1 + random.randint(0, 4))
    c = page[y0:y1, x0:x1]
    if c.shape[0] < 10 or c.shape[1] < 10:
        return crop_of(r)
    hh, ww = c.shape
    if random.random() < 0.5:
        m = cv2.getRotationMatrix2D((ww / 2, hh / 2), random.uniform(-1.0, 1.0), 1.0)
        c = cv2.warpAffine(c, m, (ww, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c = cv2.resize(c, (max(10, round(ww * random.uniform(0.9, 1.1))), hh), interpolation=cv2.INTER_AREA)
    c = cv2.convertScaleAbs(c, alpha=random.uniform(0.8, 1.2), beta=random.uniform(-20, 20))
    if random.random() < 0.25:
        c = cv2.GaussianBlur(c, (3, 3), random.uniform(0.3, 0.9))
    return c


model.Prediction = nn.Linear(model.Prediction.in_features, len(chars)).to(DEVICE)
model.load_state_dict(ckpt['state'])

model.eval()  # BatchNorm must not update its running statistics in this check
with torch.no_grad():
    x = to_tensor([crop_of(r) for r in test[:4]]).to(DEVICE)
    assert torch.allclose(run(TAIL, run(STEM, x)), fe(x), atol=1e-4), 'STEM + TAIL must equal FeatureExtraction'


cnn_params = [p for n in TAIL if n != 'relu' for p in getattr(fe, n).parameters()]
head_params = list(model.SequenceModeling.parameters()) + list(model.Prediction.parameters())
for p in model.parameters():
    p.requires_grad_(False)
for p in cnn_params + head_params:
    p.requires_grad_(True)
opt = torch.optim.AdamW([{'params': cnn_params, 'lr': CNN_LR}, {'params': head_params, 'lr': HEAD_LR}], weight_decay=1e-4)
steps_per_epoch = len(batched(train, lambda r: width_of(crop_of(r)), BUDGET))
total_steps = max(1, round(EPOCHS * steps_per_epoch))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[CNN_LR, HEAD_LR], total_steps=total_steps, pct_start=0.1)
ctc = nn.CTCLoss(blank=0, zero_infinity=True)
history, step = [{'cnn_lr': CNN_LR, 'head_lr': HEAD_LR, 'epochs': EPOCHS}], 0
CKPT = f'{DATA}/stage_b_ckpt.pt'
resume = torch.load(CKPT) if os.path.exists(CKPT) else None
if resume:
    assert resume['history'][0] == history[0], 'checkpoint was made with other settings'
    model.load_state_dict(resume['state'])
    opt.load_state_dict(resume['opt'])
    sched.load_state_dict(resume['sched'])
    history = resume['history']
    print(f"resuming at step {resume['step']}", flush=True)


def checkpoint(ep, nb, tl):
    torch.save({'state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step,
                'ep': ep, 'nb': nb, 'tl': tl, 'history': history}, CKPT + '.tmp')
    os.replace(CKPT + '.tmp', CKPT)


for ep in range(1, math.ceil(EPOCHS) + 1):
    model.train()
    fe.eval()  # keep BatchNorm running statistics fixed; batches are small and of one width
    t, tl, nb = time.time(), 0.0, 0
    if resume and ep < resume['ep']:
        continue
    # Batch order is seeded per epoch, so a resumed run skips exactly the batches it already trained on.
    for batch in batched(train, lambda r: width_of(crop_of(r)), BUDGET, random.Random(ep)):
        if step == total_steps:
            break
        if resume and (ep, nb) < (resume['ep'], resume['nb']):
            if (ep, nb + 1) == (resume['ep'], resume['nb']):
                tl, step = resume['tl'], resume['step']
            nb += 1
            continue
        x = to_tensor([augment(r) for r in batch]).to(DEVICE)
        logp = F.log_softmax(head(model, seq_features(x)), 2).permute(1, 0, 2)
        tg = [[idx[c] for c in visual(r['label'])] for r in batch]
        loss = ctc(logp.cpu(), torch.tensor([i for t_ in tg for i in t_], dtype=torch.long),
                   torch.full((len(batch),), logp.shape[0], dtype=torch.long),
                   torch.tensor([len(t_) for t_ in tg], dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cnn_params + head_params, 5)
        opt.step()
        sched.step()
        tl += loss.item()
        nb += 1
        step += 1
        if nb % 50 == 0:
            print(f'  step {nb}/{steps_per_epoch} loss {tl / nb:.3f} {time.time() - t:.0f}s', flush=True)
        if step % CKPT_EVERY == 0:
            checkpoint(ep, nb, tl)
    history.append({'epoch': ep, 'steps': nb, 'loss': round(tl / max(nb, 1), 4)})
    print(f'epoch {ep} steps {nb} loss {tl / max(nb, 1):.3f} {time.time() - t:.0f}s', flush=True)

# Reading every test crop through the whole CNN is slow on CPU, so evaluate once, at the end.
b_preds = read_crops(test)
readings = compare | {'stage_b': b_preds}
final = {}
for subject in ['all'] + sorted({r['subject'] for r in test}):
    items = test if subject == 'all' else [r for r in test if r['subject'] == subject]
    final[subject], labels = cer(items, readings, pages)
    print('final', subject, final[subject], flush=True)
    if subject == 'all':
        json.dump([{'img': r['img'], 'subject': r['subject'], 'script': r['script']}
                   | {name: rd[r['img']] for name, rd in readings.items()} | {'label': labels.get(r['img'])}
                   for r in test], open(f'{DATA}/stage_b_test.json', 'w'), ensure_ascii=False, indent=0)
history.append({'final': final})
torch.save({'state': {k: v.cpu() for k, v in model.state_dict().items()}, 'chars': chars, 'history': history},
           f'{DATA}/stage_b.pt')
json.dump(history, open(f'{DATA}/stage_b_history.json', 'w'), indent=1)
if os.path.exists(CKPT):
    os.remove(CKPT)
print(f'saved {DATA}/stage_b.pt')
