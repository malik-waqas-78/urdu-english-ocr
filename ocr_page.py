"""Read whole page images with a fine-tuned recogniser (e.g. the stage B weights from export.py).

    python ocr_page.py --weights stage_b_multisubject.pt page1.jpg [page2.jpg ...]
    python ocr_page.py --weights stage_b_multisubject.pt --json pages/*.jpg > pages.jsonl

EasyOCR's detector finds the text segments, the fine-tuned model reads each one. Text goes to stdout, one detected
segment per line, in reading order (stray answer-bubble brackets are dropped): rows top to bottom; within a row right to left when the row is mostly Urdu,
otherwise left to right. Several images are separated by a "# <path>" header. With --json, each page is one JSON
line: {"image", "lines": [{"text", "script", "conf", "box": [x0, x1, y0, y1]}]}.
"""
import argparse
import json
import os
import re
import sys

import cv2

from common import CANVAS, line_crops, load_finetuned, predict

URDU = re.compile('[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]')
LATIN = re.compile('[A-Za-z]')


def script(text):
    ur, en = len(URDU.findall(text)), len(LATIN.findall(text))
    return 'ur' if ur > en else 'en' if en > ur else 'other'


BRACKETS = set('()[]{}<>.,;:\'"|!?؟،۔ ')
def strip_noise(text):
    """'' when nothing but brackets is left, as from answer-bubble circles read as ")" or "()"."""
    text = re.sub(r'\s+', ' ', text).strip()
    return '' if set(text) <= BRACKETS else text


def reading_order(lines):
    """Group segments into rows by vertical overlap, then order each row by its main script's direction."""
    rows = []
    for ln in sorted(lines, key=lambda ln: (ln['box'][2] + ln['box'][3]) / 2):
        _, _, y0, y1 = ln['box']
        row = rows[-1] if rows else None
        if row and min(y1, row['y1']) - max(y0, row['y0']) >= 0.5 * min(y1 - y0, row['y1'] - row['y0']):
            row['items'].append(ln)
            row['y0'], row['y1'] = min(y0, row['y0']), max(y1, row['y1'])
        else:
            rows.append({'y0': y0, 'y1': y1, 'items': [ln]})
    out = []
    for row in rows:
        rtl = sum(ln['script'] == 'ur' for ln in row['items']) > len(row['items']) / 2
        out += sorted(row['items'], key=lambda ln: -ln['box'][1] if rtl else ln['box'][0])
    return out


def ocr_page(reader, model, chars, path, canvas_size=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f'cannot read image {path}')
    crops, boxes = line_crops(reader, img, canvas_size)
    if not crops:
        return []
    lines = [{'text': text, 'script': script(text), 'conf': round(conf, 3), 'box': box}
             for (text, conf), box in zip(predict(model, chars, crops), boxes)
             for text in [strip_noise(text)] if text]
    return reading_order(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('images', nargs='+')
    ap.add_argument('--weights', required=True, help='checkpoint written by export.py')
    ap.add_argument('--json', action='store_true', help='one JSON line per page instead of plain text')
    ap.add_argument('--canvas', type=int, default=CANVAS,
                    help=f'longest side the line detector sees (default {CANVAS}; lower it if memory runs out)')
    args = ap.parse_args()
    if not os.path.isfile(args.weights):
        ap.error(f'weights file not found: {args.weights}')

    reader, model, chars = load_finetuned(args.weights)
    failed = 0
    for n, path in enumerate(args.images):
        try:
            lines = ocr_page(reader, model, chars, path, args.canvas)
        except ValueError as e:
            print(e, file=sys.stderr)
            failed += 1
            continue
        if args.json:
            print(json.dumps({'image': path, 'lines': lines}, ensure_ascii=False), flush=True)
        else:
            if len(args.images) > 1:
                print(('\n' if n else '') + f'# {path}')
            print('\n'.join(ln['text'] for ln in lines), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
