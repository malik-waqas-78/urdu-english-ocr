# Urdu + English OCR for printed exam papers

A fine-tuned version of [EasyOCR](https://github.com/JaidedAI/EasyOCR)'s `arabic_g1` recogniser that reads
bilingual Urdu (Nastaliq) and English printed pages far more accurately than the original.

**Character error rate, lower is better**

| Script | EasyOCR `arabic_g1` | This model | Errors removed |
|---|---:|---:|---:|
| Urdu | 32.4 % | **9.5 %** | 71 % |
| English | 7.5 % | **3.0 %** | 60 % |

Measured on 7,500 text lines from four exam boards that were never used in training. Please read
[how this was measured](#how-this-was-measured) before quoting the numbers.

## Examples

Test-board lines, picked to show typical fixes and a remaining mistake.

| Correct text | EasyOCR `arabic_g1` | This model |
|---|---|---|
| ایک سٹیپ اپ ٹرانسفارمر میں چکروں کی نسبت | )ب( ایکسٹیپ اپڑانسفارمریں چکروں کیانسبت | ایک سٹیپ اپ ٹرانسفارمر میں چکروں کی نسبت |
| کیتھوڈ ریز کی پانچ خصوصیات لکھیے۔ | کیتھوڈ رییزکی پانیچ خصوصیات لکے _ | کیتھوڈ ریز کی پانچ خصوصیات لکھیے۔ |
| پروٹینز میں ہائیڈروجن بانڈ توڑنا | ھ پرؤٹیزیں ہائیڈ روجن بانڈتوژنا | پروٹینز میں ہائیڈروجن بانڈ تورنا |

## Use it

Needs Python 3.12. EasyOCR downloads its own detector and base weights on the first run.

```sh
git clone https://github.com/malik-waqas-78/urdu-english-ocr.git
cd urdu-english-ocr
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python ocr_page.py --weights weights/urdu_english.pt page.jpg
```

Add `--json` to get each line with its box, script and confidence:

```sh
.venv/bin/python ocr_page.py --weights weights/urdu_english.pt --json page.jpg
```

From Python:

```python
import cv2
from common import line_crops, load_finetuned, predict

reader, model, chars = load_finetuned('weights/urdu_english.pt')
image = cv2.imread('page.jpg', cv2.IMREAD_GRAYSCALE)
crops, boxes = line_crops(reader, image)
for (text, confidence), box in zip(predict(model, chars, crops), boxes):
    print(box, round(confidence, 2), text)
```

A page takes about 20 s on a 4-core CPU and 25–35 s on an 8 GB Apple M1 (about 2.6 GB of memory).
Set `DEV=cpu` to skip the GPU, or lower `--canvas` if memory runs out.

## What the model is

`weights/urdu_english.pt` (52 MB) holds only the tensors that training changed, stored as fp16: the last ResNet
block, the BiLSTM and the output layer. `common.load_finetuned` puts them on top of the public `arabic_g1`
weights. The text detector is EasyOCR's, unchanged.

## How it was trained

- 788 page images of Punjab (Pakistan) board exam papers: Chemistry, Biology and Physics, classes 9 and 10.
- Training boards gave 25,810 labelled lines, plus 8,230 lines for validation.
- Labels were transcriptions made by Google's Gemini, matched to line crops by fuzzy matching (score 75 or more).
- Stage A: image layers frozen, sequence and output layers trained (7 epochs).
- Stage B: last ResNet block also trained on augmented crops (1 epoch).

Stage A alone does most of the work (Urdu 9.9 %, English 3.1 % on the same 7,500 lines).

## How this was measured

- **Test data:** every page from four boards (Sargodha, Rawalpindi, Lahore, Gujranwala); 2,500 labelled lines per
  subject, drawn at random with a fixed seed.
- **Reference text is machine-made.** It comes from the same kind of Gemini transcriptions as the training labels,
  not from a human-checked set. Some of the remaining error is error in the reference.
- **Only matched lines are scored.** A line counts when at least one compared model's reading matches the
  transcription well enough. Lines that every model reads badly are left out, so real error on whole pages is
  higher than the table.
- **Same kind of paper.** The test boards are new to the model, but the subjects, layout and much of the wording are
  like the training papers. Expect higher error on other documents.
- **Baseline:** `arabic_g1` in full fp32. EasyOCR's default on CPU quantises it to int8.

## Limits

- Printed text only; not handwriting.
- Cannot output `°`, `μ`, `Ω`, `Σ`, `ℓ` or mathematical layout. Subscripts and superscripts come out flat.
- Urdu literature and ordinary books are outside the training data and may read poorly.
- Common Urdu mistakes: joined or split words and dropped dots.
- The detector sometimes puts two lines in one box or cuts a word in half, which the recogniser cannot repair.
- Side-by-side Urdu and English columns come out interleaved; use the `--json` boxes to split them.

## Train on your own pages

The training data is not included. Put your pages in `pairs.json`, one entry per page image:

```json
[{"key": "page-001", "board": "lahore", "subject": "physics", "image": "pages/001.jpg", "text": "the page's text"}]
```

`board` decides the split: the four test boards named in `prep.py` (`TEST_BOARDS`) are never trained on.
Change that list to match your own data, then run:

```sh
.venv/bin/python prep.py                               # cut lines, label them, cache features
.venv/bin/python train_a.py 8                          # stage A
.venv/bin/python train_b.py 1                          # stage B
.venv/bin/python export.py data/stage_b.pt mine.pt     # keep only the changed tensors
```

## Licence and credits

Apache 2.0, see [LICENSE](LICENSE). Built on [EasyOCR](https://github.com/JaidedAI/EasyOCR) by JaidedAI
(Apache 2.0); the released weights are a modification of its `arabic_g1` recogniser.
