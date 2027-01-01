import re, unicodedata
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

URDU = re.compile(r'[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]')
LATIN = re.compile(r'[A-Za-z]')

# Google writes Urdu with Arabic-Indic and Persian presentation variants; fold them to one form.
FOLD = str.maketrans({'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ه': 'ہ', 'ۃ': 'ة', '‌': '', '‍': '', '‏': '', '‎': ''})


def norm(s):
    s = unicodedata.normalize('NFC', s).translate(FOLD)
    return re.sub(r'\s+', ' ', s).strip()


def script(s):
    u, l = len(URDU.findall(s)), len(LATIN.findall(s))
    if u + l == 0:
        return 'other'
    return 'ur' if u >= l else 'en'


def page_lines(text):
    out = []
    for line in text.split('\n'):
        line = norm(line)
        if len(line) >= 3:
            out.append(line)
    return out


def snap(line, a, b):
    while a > 0 and line[a - 1] != ' ':
        a -= 1
    while b < len(line) and line[b] != ' ':
        b += 1
    return line[a:b].strip()


def best_label(preds, lines):
    """Pick the span of Google text that best matches any of the model's readings of a crop."""
    best = (0.0, None)
    for p in preds:
        p = norm(p)
        if len(p) < 3:
            continue
        for line in lines:
            al = fuzz.partial_ratio_alignment(p, line)
            if al is None or al.score <= best[0]:
                continue
            if len(p) <= len(line):
                cand = snap(line, al.dest_start, al.dest_end)
            else:
                cand = line
            ratio = len(cand) / max(len(p), 1)
            if 0.6 <= ratio <= 1.6:
                best = (al.score, cand)
    return best


MIN_SCORE = 75
ASCII = str.maketrans({'–': '-', '—': '-', '‘': "'", '’': "'", '“': '"', '”': '"', '×': 'x', '…': '...', '\u00a0': ' '})


def clean(s):
    return norm(s).translate(ASCII)


def cer(items, readings, pages, labels=None):
    """CER per script against the reference text, for each named set of readings (img path -> text), with and
    without spaces (Nastaliq often shows no gap between words, and the references always have one).
    Each line's label is re-picked from all readings, so no model is judged against a span
    chosen only from its own output. Pass `labels` (img path -> label) to score against fixed labels instead."""
    tot, picked = {}, {}
    for r in items:
        if labels is not None:
            lab = labels.get(r['img'])
        else:
            s, lab = best_label([r['base']] + [rd[r['img']] for rd in readings.values()], pages[r['key']])
            lab = clean(lab) if lab and s >= MIN_SCORE else None
        if not lab:
            continue
        picked[r['img']] = lab
        for name, rd in readings.items():
            p = clean(rd[r['img']])
            d = Levenshtein.distance(p, lab)
            d_ns = Levenshtein.distance(p.replace(' ', ''), lab.replace(' ', ''))
            for key in (r['script'], 'all'):
                t = tot.setdefault((key, name), [0, 0, 0, 0, 0])
                t[0] += d
                t[1] += len(lab)
                t[2] += 1
                t[3] += d_ns
                t[4] += len(lab.replace(' ', ''))
    last = list(readings)[-1]
    res = {f'{k}/{n}': round(100 * v[0] / max(v[1], 1), 2) for (k, n), v in tot.items()}
    res |= {f'{k}/{n}/nospace': round(100 * v[3] / max(v[4], 1), 2) for (k, n), v in tot.items()}
    res |= {f'{k}/lines': v[2] for (k, n), v in tot.items() if n == last}
    return res, picked
