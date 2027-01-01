"""Cut each paper into line images, read them with the public model, and label them from the paper's text.

    python prep.py [pairs.json] [out_dir] [earlier meta.jsonl to reuse]
    SHARD=0/2 THREADS=2 python prep.py ...   # one of two processes; each writes out_dir/meta-<i>.jsonl

Each line is read twice to pick its label: by the public model and, if weights/stage_a.pt exists, by the earlier
fine-tuned model (cheap: it reuses the same cached CNN features). The second reading finds labels for many Urdu lines
the public model reads too badly to match. The page's crops, features and public readings are reused from an
earlier run for the same image when one is given. Resumes by page.
"""
import faulthandler, glob, json, os, sys, time
import cv2
import numpy as np
import torch
from common import line_crops, load_finetuned, load_reader, model_chars, predict, raw_model, read_features
from labels import best_label, page_lines, script

faulthandler.enable()  # a native crash (e.g. in the MPS backend) prints a stack instead of exiting silently

TEST_BOARDS = {'sargodha', 'rawalpindi', 'lahore', 'gujranwala'}
PAIRS = sys.argv[1] if len(sys.argv) > 1 else 'pairs.json'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data'
REUSE = sys.argv[3] if len(sys.argv) > 3 else None
FT = 'weights/stage_a.pt'
os.makedirs(f'{OUT}/crops', exist_ok=True)
os.makedirs(f'{OUT}/feat', exist_ok=True)

pairs = json.load(open(PAIRS))
META = f'{OUT}/meta.jsonl'
if os.environ.get('SHARD'):
    i, n = map(int, os.environ['SHARD'].split('/'))
    pairs, META = pairs[i::n], f'{OUT}/meta-{i}.jsonl'
if os.environ.get('THREADS'):
    torch.set_num_threads(int(os.environ['THREADS']))
done = {json.loads(l)['key'] for f in glob.glob(f'{OUT}/meta*.jsonl') for l in open(f)}
earlier = {}
if REUSE:
    # The earlier run's pairs file sits next to its data folder and maps each page key to its image.
    old_pairs = {p['key']: p['image'] for p in json.load(open(os.path.join(os.path.dirname(REUSE), '..', 'pairs.json')))}
    for l in open(REUSE):
        r = json.loads(l)
        earlier.setdefault(os.path.abspath(old_pairs[r['key']]), []).append(r)

reader = load_reader()
model = raw_model(reader)
chars = model_chars(reader)
ft = load_finetuned(FT)[1:] if os.path.exists(FT) else None
meta = open(META, 'a')
for n, p in enumerate(pairs):
    if p['key'] in done:
        continue
    t = time.time()
    old = earlier.get(os.path.abspath(p['image']))
    if old:
        kept = [r['box'] for r in old]
        paths = [r['img'] for r in old]
        feats = [r['feat'] for r in old]
        preds = [(r['base'], r['base_conf']) for r in old]
        t1 = t
    else:
        img = cv2.imread(p['image'], cv2.IMREAD_GRAYSCALE)
        crops, kept = line_crops(reader, img)
        t1 = time.time()
        paths = [f"{OUT}/crops/{p['key']}-{i:03d}.png" for i in range(len(crops))]
        feats = [f"{OUT}/feat/{p['key']}-{i:03d}.npy" for i in range(len(crops))]
        preds = predict(model, chars, crops, save_feats=feats)
        for c, path in zip(crops, paths):
            cv2.imwrite(path, c)
    ft_preds = read_features(*ft, [np.load(f) for f in feats]) if ft else [None] * len(feats)
    lines = page_lines(p['text'])
    rows = []
    for i, (box, (txt, conf), ft_txt) in enumerate(zip(kept, preds, ft_preds)):
        score, label = best_label([txt] + ([ft_txt] if ft_txt else []), lines)
        rows.append({'key': p['key'], 'board': p['board'], 'class': p.get('class', '9'),
                     'subject': p.get('subject', 'physics'), 'set': p.get('set'), 'verified': p.get('verified'),
                     'split': 'test' if p['board'] in TEST_BOARDS else 'train', 'img': paths[i], 'feat': feats[i],
                     'box': box, 'base': txt, 'base_conf': round(conf, 3), 'ft': ft_txt,
                     'label': label, 'score': round(score, 1), 'script': script(label or ft_txt or txt)})
    for r in rows:
        meta.write(json.dumps(r, ensure_ascii=False) + '\n')
    meta.flush()
    ok = sum(1 for r in rows if r['score'] >= 75)
    how = 'reused' if old else f'detect={t1 - t:.0f}s read={time.time() - t1:.0f}s'
    print(f"{n + 1}/{len(pairs)} {p['key']} lines={len(rows)} labelled={ok} {how}", flush=True)
print('DONE')
