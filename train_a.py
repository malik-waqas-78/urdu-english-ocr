"""Stage A: keep EasyOCR's image layers fixed, fine-tune its sequence and output layers on our papers.

    python train_a.py [epochs] [data_dir] [pairs.json]

Reads data_dir/meta*.jsonl (from prep.py) and writes stage_a.pt, stage_a_history.json and stage_a_test.json
into data_dir. Progress each epoch is scored against labels fixed at the start; the final report re-picks each
test line's label from every model's reading and gives CER per subject.

After training, a few weight-space variants are scored on a validation split of the training boards (about 15%
of the papers, never trained on): the mean of the last 3 epochs, and the learned change scaled by alpha
(interpolating towards, or extrapolating away from, the starting weights). The best one is kept as "tuned".

EVAL_ONLY=1 skips training and runs the tuning and final report on the model a stopped run left in stage_a.pt.
"""
import copy, glob, json, os, random, sys, time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import DEVICE, load_reader, raw_model, model_chars, decode, head, visual
from bidi import get_display
from labels import MIN_SCORE, clean, cer, page_lines

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
DATA = sys.argv[2] if len(sys.argv) > 2 else 'data'
PAIRS = sys.argv[3] if len(sys.argv) > 3 else 'pairs.json'
random.seed(0)
torch.manual_seed(0)

# Output rows to add, each started as a copy of the character it looks like.
LOOKALIKE = {'۔': '-', '۰': '٠', '۱': '١', '۲': '٢', '۳': '٣', '۴': '٤', '۵': '٥', '۶': '٦', '۷': '٧', '۸': '٨', '۹': '٩'}
reader = load_reader()
model = raw_model(reader).float().to(DEVICE)
chars = model_chars(reader)

rows = [json.loads(l) for f in sorted(glob.glob(f'{DATA}/meta*.jsonl')) for l in open(f)]
for r in rows:
    r.setdefault('subject', 'physics')
    r.setdefault('class', '9')
    if r['label']:
        r['label'] = clean(r['label'])

new = sorted({c for r in rows if r['label'] and r['score'] >= MIN_SCORE for c in r['label'] if c not in chars and c in LOOKALIKE})
chars = chars + new
idx = {c: i for i, c in enumerate(chars)}

W, b = model.Prediction.weight.data, model.Prediction.bias.data
head_layer = nn.Linear(W.shape[1], len(chars)).to(DEVICE)
head_layer.weight.data = torch.cat([W] + [W[chars.index(LOOKALIKE[c])][None].clone() for c in new])
head_layer.bias.data = torch.cat([b] + [b[chars.index(LOOKALIKE[c])][None] - 1.0 for c in new])
model.Prediction = head_layer
print('added output rows by hand:', ' '.join(f'{c}<-{LOOKALIKE[c]}' for c in new))


def usable(r):
    return r['label'] and r['score'] >= MIN_SCORE and all(c in idx for c in r['label']) and len(r['label']) >= 2


sets_by_subject = {}
for r in rows:
    if r['split'] == 'train':
        sets_by_subject.setdefault(r['subject'], set()).add(r.get('set') or r['key'])
val_sets = set()
for subject, ids in sorted(sets_by_subject.items()):
    ids = sorted(ids)
    random.Random(1).shuffle(ids)
    val_sets |= set(ids[:round(0.15 * len(ids))])
for r in rows:
    if r['split'] == 'train' and (r.get('set') or r['key']) in val_sets:
        r['split'] = 'val'
train = [r for r in rows if r['split'] == 'train' and usable(r)]
val = [r for r in rows if r['split'] == 'val']
test = [r for r in rows if r['split'] == 'test']
skipped = Counter(c for r in rows if r['split'] == 'train' and r['label'] and r['score'] >= MIN_SCORE and not usable(r)
                  for c in set(r['label']) if c not in idx)
print(f'train lines {len(train)} {dict(Counter(r["subject"] for r in train))}, val lines {len(val)}, test lines {len(test)}')
print('characters the model lacks, by lines skipped:', skipped.most_common(15))

feat_cache, feat_len = {}, {}


def feat(r):
    """fp16; batches are converted to fp32. Only training lines stay in memory: with validation and test lines too,
    the 788-page run needs about 10 GB, more than a free Colab machine has. The others are read from disk each time."""
    if r['feat'] in feat_cache:
        return feat_cache[r['feat']]
    f = torch.from_numpy(np.load(r['feat']).astype(np.float16))
    if r['split'] == 'train':
        feat_cache[r['feat']] = f
    return f


def length(r):
    if r['feat'] not in feat_len:
        feat_len[r['feat']] = np.load(r['feat'], mmap_mode='r').shape[0]
    return feat_len[r['feat']]


def by_len(items, n=48):
    groups = {}
    for r in items:
        groups.setdefault(length(r), []).append(r)
    out = []
    for T, g in groups.items():
        random.shuffle(g)
        out += [g[s:s + n] for s in range(0, len(g), n)]
    random.shuffle(out)
    return out


@torch.no_grad()
def read_all(items):
    model.eval()
    out = {}
    for batch in by_len(items, 96):
        f = torch.stack([feat(r) for r in batch]).float().to(DEVICE)
        ind = head(model, f).argmax(2).cpu().numpy()
        for r, k in zip(batch, ind):
            out[r['img']] = get_display(decode(k, chars))
    return out


pages = {p['key']: page_lines(p['text']) for p in json.load(open(PAIRS))}
base_preds = read_all(test)
old_preds = {r['img']: r['ft'] for r in test if r.get('ft') is not None}
compare = {'before': base_preds} | ({'physics_only': old_preds} if len(old_preds) == len(test) else {})
res, fixed = cer(test, compare, pages)
print('start', res, flush=True)
val_labels = cer(val, {'before': read_all(val)}, pages)[1] if val else {}


def save(readings, labels):
    """Written every epoch, so a run stopped early still leaves its latest model and readings."""
    json.dump([{'img': r['img'], 'subject': r['subject'], 'class': r['class'], 'script': r['script']}
               | {name: rd[r['img']] for name, rd in (compare | readings).items()} | {'label': labels.get(r['img'])}
               for r in test], open(f'{DATA}/stage_a_test.json', 'w'), ensure_ascii=False, indent=0)
    torch.save({'state': {k: v.cpu() for k, v in model.state_dict().items()}, 'chars': chars, 'added': new,
                'history': history}, f'{DATA}/stage_a.pt')
    json.dump(history, open(f'{DATA}/stage_a_history.json', 'w'), indent=1)


TRAINED = ('SequenceModeling.', 'Prediction.')


def trained_state():
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(TRAINED)}


start_state, snapshots = trained_state(), []
params = list(model.SequenceModeling.parameters()) + list(model.Prediction.parameters())
opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
ctc = nn.CTCLoss(blank=0, zero_infinity=True)
drop = nn.Dropout(0.1)
steps = EPOCHS * len(by_len(train))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=steps, pct_start=0.1)
history = []
if os.environ.get('EVAL_ONLY'):
    # Skip training: tune and evaluate the model a stopped run saved (optimizer state is not saved, so no resume).
    ck = torch.load(f'{DATA}/stage_a.pt')
    assert ck['chars'] == chars, 'saved model has different output characters'
    model.load_state_dict(ck['state'])
    history = [h for h in ck['history'] if 'epoch' in h]
    snapshots = [trained_state()]
    print(f'evaluating the saved model from epoch {len(history)}', flush=True)
for ep in range(1, EPOCHS + 1) if not snapshots else []:
    model.train()
    model.FeatureExtraction.eval()
    t, tl, nb = time.time(), 0.0, 0
    for batch in by_len(train):
        f = drop(torch.stack([feat(r) for r in batch]).float().to(DEVICE))
        logp = F.log_softmax(head(model, f), 2).permute(1, 0, 2)
        tg = [[idx[c] for c in visual(r['label'])] for r in batch]
        tgt = torch.tensor([i for t_ in tg for i in t_], dtype=torch.long)
        loss = ctc(logp.cpu(), tgt, torch.full((len(batch),), logp.shape[0], dtype=torch.long),
                   torch.tensor([len(t_) for t_ in tg], dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5)
        opt.step()
        sched.step()
        tl += loss.item()
        nb += 1
    preds = read_all(test)
    res, _ = cer(test, compare | {'after': preds}, pages, labels=fixed)
    history.append({'epoch': ep, 'loss': round(tl / nb, 4)} | res)
    print(f'epoch {ep} loss {tl / nb:.3f} {time.time() - t:.0f}s', res, flush=True)
    save({'after': preds}, fixed)
    snapshots = (snapshots + [trained_state()])[-3:]

# Weight-space variants, chosen on the validation split.
last = snapshots[-1]
mean3 = {k: sum(s[k] for s in snapshots) / len(snapshots) for k in last}
sources = {'last': last} | ({'mean': mean3} if len(snapshots) > 1 else {})
variants = {'last': last} | ({f'mean of last {len(snapshots)}': mean3} if len(snapshots) > 1 else {})
for alpha in (0.7, 0.85, 1.15, 1.3):
    for name, src in sources.items():
        variants[f'{name}, alpha {alpha}'] = {k: start_state[k] + alpha * (src[k] - start_state[k]) for k in src}
scores = {}
for name, state in variants.items() if val_labels else []:
    model.load_state_dict(state, strict=False)
    r, _ = cer(val, {'v': read_all(val)}, pages, labels=val_labels)
    scores[name] = r
    print(f"val {name:22} all {r['all/v']:6.2f}  en {r.get('en/v', 0):6.2f}  ur {r.get('ur/v', 0):6.2f}", flush=True)
best = min(scores, key=lambda n: scores[n]['all/v']) if scores else 'last'  # no validation lines: keep the last epoch
print('tuned =', best, flush=True)
model.load_state_dict(last, strict=False)
preds = read_all(test)
model.load_state_dict(variants[best], strict=False)
tuned = read_all(test)
history.append({'val': scores, 'tuned': best})

final = {}
for subject in ['all'] + sorted({r['subject'] for r in test}):
    items = test if subject == 'all' else [r for r in test if r['subject'] == subject]
    final[subject], labels = cer(items, compare | {'after': preds, 'tuned': tuned}, pages)
    print('final', subject, final[subject], flush=True)
    if subject == 'all':
        save({'after': preds, 'tuned': tuned}, labels)
history.append({'final': final})
json.dump(history, open(f'{DATA}/stage_a_history.json', 'w'), indent=1)
print(f'saved {DATA}/stage_a.pt')
