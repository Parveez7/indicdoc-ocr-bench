# IndicDoc OCR Bench

Which free OCR engine should you use for Indian documents on a normal CPU, and does image clean-up help? This project tests Tesseract, EasyOCR and PaddleOCR on 176 synthetic English, Hindi and Kannada pages, and includes a web demo to compare them side by side.

**[Try the live demo](https://indicdoc-ocr-bench.vercel.app)**. It shows the recorded results of all three engines and reads your own images with Tesseract, inside your browser.

![The demo: a tilted form read by an engine, with boxes on the image and the text and fields beside it](docs/images/demo.png)

## Key results

<!-- results:start (checked against results/benchmark_summary.json by tests/test_readme.py) -->
| Engine | Clean-up | CER % | 95% interval | WER % | Fields right % | Median ms per page | Pages |
|---|---|---:|---:|---:|---:|---:|---:|
| EasyOCR | Basic | 3.62 | 2.19 to 5.43 | 12.59 | 94.7 | 9391 | 176 |
| PaddleOCR | None | 3.89 | 2.55 to 5.50 | 8.83 | 94.7 | 755 | 176 |
| PaddleOCR | Basic | 4.06 | 2.67 to 5.70 | 9.15 | 96.9 | 1441 | 176 |
| EasyOCR | None | 4.43 | 2.98 to 6.23 | 14.87 | 93.0 | 2787 | 176 |
| Tesseract | Full | 6.61 | 4.20 to 9.17 | 11.26 | 79.1 | 358 | 176 |
| Tesseract | None | 8.19 | 5.06 to 11.68 | 10.69 | 88.7 | 383 | 176 |
<!-- results:end -->

CER and WER are the shares of characters and words that are wrong, so lower is better. Fields are exact matches on 416 values such as totals, dates and names. Two pipelines per engine are shown; all 12 combinations are in [`benchmark_summary.json`](results/benchmark_summary.json).

Machine: Intel Xeon at 2.10 GHz, 4 logical cores, 16.9 GB RAM, no GPU, Python 3.13. Models were loaded before timing. Versions: Tesseract 5.3.4, EasyOCR 1.7.2, PaddleOCR 3.8.0.

**EasyOCR and PaddleOCR are tied on accuracy here.** The gap at the top is 0.27 points, with an interval from -1.38 to 1.68. PaddleOCR is about 12 times faster.

![Accuracy against latency for every engine and pipeline](results/charts/accuracy_vs_latency.png)

**What to use**

| Documents | Suggestion |
|---|---|
| English or Hindi, any quality | PaddleOCR without clean-up |
| Clean scans, including Kannada | Tesseract without clean-up: 0.35% CER on the 128 clean pages, with 4 to 8 MB of models |
| Kannada phone photos | EasyOCR, although it is slow |

## What I learned

1. **No engine is best everywhere.** On clean pages Tesseract has the lowest error rate (0.35%). On phone photos it has the highest (28.90%, against 9.73% for EasyOCR and 6.83% for PaddleOCR).
2. **Clean-up often hurts.** The full pipeline doubled EasyOCR's error rate, from 4.43% to 9.24%, and also made PaddleOCR worse. It should answer a measured problem: for Tesseract, thresholding cut errors under a hard shadow from 67.04% to 0.85%.
3. **The surprise: no engine can read ₹.** It is printed on 22 pages and was never recognised. On clean pages, all three engines got every total right after "Rs." (30 of 30). After ₹, PaddleOCR got 6 of 18, usually because it read the sign as a 7.
4. **Hindi support does not imply Kannada support.** PaddleOCR has 0.70% CER on clean Hindi pages and 18.85% on clean Kannada pages, where its model is one from an older generation.
5. **The main limitation: these pages are synthetic.** They are cleaner and simpler than real documents. The numbers compare engines and do not predict accuracy on your files.

The [research note](docs/research-note.md) has the four hypotheses, their verdicts and the evidence.

## How it works

```mermaid
flowchart LR
  A[Page image] --> B[Clean-up pipeline]
  B --> C[Tesseract]
  B --> D[EasyOCR]
  B --> E[PaddleOCR]
  C & D & E --> F[Reading order]
  F --> G[CER, WER, latency]
  F --> H[Field rules]
  T[Ground truth] --> G
  T --> H
  G & H --> R[Tables, charts, failures]
  F --> W[API and web demo]
```

1. **Clean-up.** Four pipelines, from nothing at all to denoise, deskew, contrast and thresholding.
2. **OCR.** Each engine sits behind the same small interface and runs with its default settings.
3. **Reading order.** One shared step sorts the boxes into lines, so that layout differences do not distort the comparison.
4. **Fields.** Rules find a label such as "Grand Total", then a value of the right shape next to it or below it.
5. **Scoring.** Raw output is saved first and scored afterwards, so every number can be recomputed without running OCR again.

The benchmark and the demo call the same function. More detail: [architecture](docs/architecture.md).

## Dataset

| Slice | Pages | Content |
|---|---:|---|
| Printed English | 24 | notices with paragraphs |
| Mixed Indic | 32 | 16 English and Hindi, 16 English and Kannada |
| Invoice | 24 | GST-style layouts with a table and totals |
| Form | 24 | name, date of birth, phone, city, PIN code |
| Receipt | 24 | items and a total |
| Phone photo | 48 | pages from above with tilt, perspective, blur, low light, shadow, low resolution, JPEG or a mix |

**All pages are synthetic.** The program draws every page, so the correct text is known exactly and no personal data is involved. All names, companies and numbers are invented. One seed (2026) reproduces the whole set. The [dataset card](data/README.md) covers the design and its biases.

## Quickstart

You need Python 3.10 or newer (tested on 3.13), and Tesseract with its Hindi and Kannada packs. On Ubuntu or Debian:

```bash
sudo apt-get install -y tesseract-ocr tesseract-ocr-hin tesseract-ocr-kan libfribidi0
```

On macOS: `brew install tesseract tesseract-lang fribidi`.

Get the code, then install and test:

```bash
git clone https://github.com/Parveez7/indicdoc-ocr-bench.git
cd indicdoc-ocr-bench
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Start the demo at http://localhost:8000:

```bash
uvicorn app.main:app
```

PaddleOCR is optional. Without it, the demo and the benchmark skip that engine and say so:

```bash
pip install -r requirements-paddle.txt
```

EasyOCR and PaddleOCR download their models on first use. If one is missing, the others still run.

### Repeat the benchmark

The dataset and the raw OCR output are in the repository. This recomputes every number and chart in seconds:

```bash
python scripts/run_benchmark.py --score-only
```

This runs all OCR again, which took about 80 minutes on the machine above:

```bash
python scripts/run_benchmark.py --fresh
```

A quick try with one engine and one slice, written to a separate folder:

```bash
python scripts/run_benchmark.py --engines tesseract --slices form --out /tmp/quick
```

`python data/generate_dataset.py --out data/dev --seed 7` makes a separate development set. The field rules were written on that one, never on the evaluation pages.

### Put the demo online

`npm run build` writes a static site to `public/`, ready for Vercel. PyTorch does not fit in a Vercel function, so that site shows results recorded during the benchmark and runs Tesseract in the visitor's browser for uploads. The `Dockerfile` is meant for hosting the full demo elsewhere. It has not been tested yet.

## Failure cases

Red boxes are wrong and green boxes are right. Text without a box was not found at all.

| Tesseract finds nothing on a tilted form | PaddleOCR misreads Kannada | Strong blur defeats every engine |
|---|---|---|
| ![Tilted form on a desk with no boxes](results/failures/tesseract_1_photo_tilt_form_000.jpg) | ![Kannada notice with many red boxes](results/failures/paddleocr_3_photo_jpeg_mixed_indic_kn_013.jpg) | ![Blurred invoice with mostly red boxes](results/failures/easyocr_1_photo_blur_invoice_002.jpg) |
| 100% CER with full clean-up | 30.9% CER, heavy JPEG compression | 80.0% CER for EasyOCR |

[All nine worst pages](results/failures/README.md), with the expected and predicted text.

![Error rate by kind of photo damage](results/charts/cer_by_degradation.png)

## Limitations and next experiments

- Synthetic pages, one font family and 16 sentences per Indic language. No handwriting.
- Six pages per kind of damage, so only large effects can be seen.
- The field rules know these layouts. New layouts would score lower.
- The Hindi and Kannada sentences have not been checked by a native reader.
- One pipeline (Full, no threshold) adds a white border that makes Tesseract fail on dark pages. It is reported and not fixed, so that the evaluation set stays untouched by tuning.

Next: a small real test set without personal data, a fine-tuned Kannada recogniser that has also seen ₹, clean-up chosen per page, and an ONNX export with quantisation.

## Licence and credits

Code and generated data: [MIT](LICENSE). The pages use [Noto fonts](https://fonts.google.com/noto) and the site uses [Anek](https://fonts.google.com/specimen/Anek+Latin), both under the SIL Open Font License. Engines: [Tesseract](https://github.com/tesseract-ocr/tesseract), [EasyOCR](https://github.com/JaidedAI/EasyOCR) and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), all Apache 2.0. The static demo uses [tesseract.js](https://github.com/naptha/tesseract.js), also Apache 2.0.
