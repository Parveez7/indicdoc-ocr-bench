# Which open-source OCR engine suits Indian documents, and does image clean-up help?

A small benchmark of Tesseract, EasyOCR and PaddleOCR on English, Hindi and Kannada pages, run on a CPU.

## 1. Question

Invoices, forms, receipts and notices in India mix scripts and often arrive as phone photos. Two questions matter when choosing a free, local OCR engine:

1. Which engine makes the fewest mistakes on which kind of page, and at what speed?
2. Does the usual image clean-up (deskew, contrast, thresholding) help or hurt each engine?

Four hypotheses were written down before the first run:

- **H1.** Thresholding helps Tesseract but hurts EasyOCR and PaddleOCR.
- **H2.** Deskew gives the largest gain on phone photos.
- **H3.** Upscaling helps low-resolution images, but on clean pages it adds latency for little gain.
- **H4.** Mixed Indic pages are the weakest slice for all engines, and preprocessing cannot fix script coverage.

## 2. Dataset

176 synthetic pages with exact ground truth: 24 printed English notices, 32 mixed Indic notices (16 with Hindi, 16 with Kannada), 24 invoices, 24 forms, 24 receipts and 48 simulated phone photos. The photos are clean pages from the other slices with one of eight kinds of damage, six pages per kind. Everything comes from one seed (2026) and can be regenerated. The [dataset card](../data/README.md) has the details.

**Biases that affect the results**

- The print is clean and the layouts are simple. There are no stamps, folds, handwriting or real camera noise. Errors on real documents will be higher.
- All text uses Noto fonts, which are common in OCR training data.
- Hindi and Kannada text comes from 16 sentences each, so pages repeat content.
- "Clean pages" below means the 128 pages outside the phone-photo slice.

The numbers are for comparing engines under the same conditions. They do not predict accuracy on real documents.

## 3. Engines and preprocessing

| Engine | Version | Detection | Recognition | Model files, English |
|---|---|---|---|---:|
| Tesseract | 5.3.4 | classic layout analysis | LSTM | 4 MB |
| EasyOCR | 1.7.2 | CRAFT | CRNN | 98 MB |
| PaddleOCR | 3.8.0 (paddlepaddle 3.2.2) | PP-OCRv5 mobile | PP-OCRv5 mobile; PP-OCRv3 mobile for Kannada | 13 MB |

All engines run with default settings, know which languages are on the page, and pass through the same reading-order step.

| Pipeline | Steps |
|---|---|
| None | original image |
| Basic | grayscale, upscale 2x, CLAHE |
| Full | grayscale, median denoise, deskew, CLAHE, adaptive threshold, white border |
| Full, no threshold | the same as Full, without the threshold |

An ablation also ran each step alone on the phone photos, and upscaling alone on every slice.

## 4. Metrics

- **CER and WER**: edit distance divided by reference length, pooled over all pages in a group. Text is normalised to Unicode NFC and whitespace is collapsed. Punctuation counts.
- **Field accuracy**: exact match after removing harmless formatting such as thousands separators. The field rules find all 312 fields on the clean pages when given perfect text, so remaining errors come from OCR.
- **Latency**: preprocessing plus OCR per page, after the models are loaded.
- **Intervals**: 95% bootstrap over pages. Effects of preprocessing are paired: the same page with and without it. "Unclear" means that the interval includes zero.

Machine: Intel Xeon at 2.10 GHz, 4 logical cores, 16.9 GB RAM, no GPU, Linux.

## 5. Results

### Overall

| Engine | Clean-up | CER % (95% interval) | WER % | Fields % | Median ms |
|---|---|---:|---:|---:|---:|
| EasyOCR | Basic | 3.62 (2.19 to 5.43) | 12.59 | 94.7 | 9391 |
| PaddleOCR | None | 3.89 (2.55 to 5.50) | 8.83 | 94.7 | 755 |
| PaddleOCR | Basic | 4.06 (2.67 to 5.70) | 9.15 | 96.9 | 1441 |
| EasyOCR | None | 4.43 (2.98 to 6.23) | 14.87 | 93.0 | 2787 |
| PaddleOCR | Full, no threshold | 4.73 (3.10 to 6.51) | 10.45 | 92.8 | 712 |
| EasyOCR | Full, no threshold | 6.50 (4.41 to 9.10) | 19.89 | 83.9 | 3178 |
| Tesseract | Full | 6.61 (4.20 to 9.17) | 11.26 | 79.1 | 358 |
| PaddleOCR | Full | 6.72 (4.55 to 9.21) | 14.23 | 81.7 | 775 |
| Tesseract | None | 8.19 (5.06 to 11.68) | 10.69 | 88.7 | 383 |
| EasyOCR | Full | 9.24 (7.10 to 11.90) | 29.35 | 80.3 | 3144 |
| Tesseract | Full, no threshold | 10.32 (6.53 to 14.55) | 12.82 | 81.5 | 342 |
| Tesseract | Basic | 12.18 (8.59 to 16.24) | 15.75 | 73.8 | 484 |

176 pages per row, 416 fields. EasyOCR with Basic has the lowest CER, but its lead over PaddleOCR without clean-up is 0.27 points with an interval from -1.38 to 1.68. This benchmark cannot separate the two on accuracy. PaddleOCR is about 12 times faster.

The overall ranking also depends on the mix of pages. Tesseract is last overall because of the phone photos. On the clean pages it is first.

### By slice (CER %, no clean-up)

| Slice | Pages | Tesseract | EasyOCR | PaddleOCR |
|---|---:|---:|---:|---:|
| Printed English | 24 | 0.03 | 1.13 | 0.12 |
| Mixed Indic | 32 | 0.65 | 4.29 | 9.91 |
| Invoice | 24 | 0.51 | 1.61 | 0.09 |
| Form | 24 | 0.02 | 1.20 | 0.00 |
| Receipt | 24 | 0.38 | 3.62 | 0.19 |
| Phone photo | 48 | 28.90 | 9.73 | 6.83 |
| All clean pages | 128 | 0.35 | 2.43 | 2.78 |

### By language, clean pages (CER %, no clean-up)

| Languages | Pages | Tesseract | EasyOCR | PaddleOCR |
|---|---:|---:|---:|---:|
| English | 96 | 0.23 | 1.73 | 0.11 |
| English and Hindi | 16 | 0.89 | 5.55 | 0.70 |
| English and Kannada | 16 | 0.42 | 3.06 | 18.85 |

### Single steps on phone photos (change in CER, percentage points)

| Step alone | Tesseract | EasyOCR | PaddleOCR |
|---|---:|---:|---:|
| Deskew | **-6.54 (-14.25 to -0.93)** | **-0.21 (-0.47 to -0.04)** | +0.04 (-0.01 to +0.12) |
| Upscale 2x | +0.64 (-3.91 to +5.14) | -0.87 (-2.14 to +0.07) | +0.68 (-0.70 to +2.47) |
| Denoise | **+4.58 (+0.25 to +9.04)** | **+6.71 (+2.63 to +12.05)** | **+2.62 (+0.02 to +5.89)** |
| CLAHE | **+5.92 (+0.56 to +12.17)** | -0.19 (-0.57 to +0.15) | +0.26 (-0.23 to +0.74) |
| Adaptive threshold | -1.54 (-12.47 to +9.35) | **+8.75 (+4.63 to +13.30)** | **+5.02 (+2.21 to +8.37)** |

48 pages per row. Negative is better. Bold means that the interval excludes zero.

Denoising hurt all three engines. Most of the damage is on low-resolution pages, where a 3x3 median filter wipes out thin strokes: Tesseract went from 15.99% to 37.67%, EasyOCR from 12.93% to 60.86% and PaddleOCR from 6.55% to 30.99%. It did help Tesseract in low light, from 13.95% to 1.17%.

### Verdicts

**H1: supported for EasyOCR and PaddleOCR, mixed for Tesseract.** On photos, thresholding alone raised the CER by 8.75 points for EasyOCR and 5.02 for PaddleOCR. Inside the Full pipeline it also hurt both on clean pages (2.19 and 0.50 points).

For Tesseract, thresholding alone changes the CER on photos by -1.54 points (-12.47 to 9.35), which is unclear. The average hides two opposite effects. Hard shadows go from 67.04% to 0.85%. Perspective photos go from 1.26% to 22.15%, and tilted ones from 35.20% to 50.39%. Within the Full pipeline, thresholding looks clearly helpful on photos (-13.76, from -25.02 to -2.89), but part of that is repair of a problem that the pipeline itself causes (see section 6, "White border").

**H2: supported for Tesseract only.** Deskew was the only single step that clearly helped Tesseract on photos (-6.54 points), and it took the six tilted pages from 35.20% to 2.61%. EasyOCR gained only 0.21 points and PaddleOCR nothing measurable: their detectors already cope with up to 9 degrees of tilt.

**H3: mostly supported, with two surprises.** On the six low-resolution photos, upscaling alone cut the CER from 15.99% to 1.38% for Tesseract, from 12.93% to 4.78% for EasyOCR and from 6.55% to 3.62% for PaddleOCR. The first surprise is that on clean pages it did not just waste time for Tesseract. It did damage: forms went from 0.02% to 11.72%, because layout analysis dropped whole blocks. The second is that EasyOCR gained on clean pages too: Basic, which includes upscaling, took it from 2.43% to 1.68%, at more than three times the latency. PaddleOCR behaved as predicted: Basic changed little on clean pages (2.78% to 2.92%) and nearly doubled the time.

**H4: first half rejected, second half supported.** For Tesseract and EasyOCR the weakest slice is phone photos, not mixed Indic. For PaddleOCR it is mixed Indic, and only because of Kannada: 18.85% on Kannada pages against 0.70% on Hindi pages. No pipeline fixed that. The best of the four left Kannada at 18.85%.

## 6. Failure taxonomy

**Script coverage.** PaddleOCR has no PP-OCRv5 recogniser for Kannada, so it uses an older PP-OCRv3 model. Its dictionary contains every character needed here, but it confuses vowel signs and conjuncts. "ಸಭೆ ಮಧ್ಯಾಹ್ನ ಮೂರು ಗಂಟೆಗೆ ನಡೆಯಲಿದೆ." came out as "ಸಭಿಮಧಾೃಹೃಮೂರುಗಂಟೆಗಿನಡೆಯಲದೆ." on a clean page (`mixed_indic_kn_001`).

**The rupee sign.** ₹ is printed on 22 pages, and no engine read it on any of them, with any pipeline. It is missing from the alphabets of the Tesseract and EasyOCR models used here. PaddleOCR's English dictionary includes it, but the model never produced it and usually wrote 7. On clean invoices and receipts without clean-up:

| Printed before the total | Pages | Tesseract right | EasyOCR right | PaddleOCR right |
|---|---:|---:|---:|---:|
| Rs. | 30 | 30 | 30 | 30 |
| ₹ | 18 | 15 | 10 | 6 |

**Layout and reading order.** Tesseract's errors on clean pages after Basic are mostly missing text, not misread text. On `form_006` the CER went from 0% to 37.7% because the ruled area was skipped entirely.

**Sensitivity to damage.** Tesseract is fragile: without clean-up it reaches 67.04% on hard shadows, 35.20% on tilt and 70.27% on combined damage, where EasyOCR and PaddleOCR stay under 5%. Strong blur defeats all three: 32.44%, 45.25% and 23.20%.

**White border.** With Full, no threshold, Tesseract scored 100% CER on all six low-light pages. The pipeline ends by adding a white border. Tesseract picks one brightness level to separate ink from paper, and with a white frame around a dark page, the whole page falls on the ink side. It then reports an empty page. This is a flaw in the pipeline, found by looking at the evaluation results. It was left in place and is reported here, because fixing it now and quoting the better number would be tuning on the evaluation set.

**Field extraction.** One wrong character is enough. PaddleOCR reads invoices at 0.09% CER, yet gets the total right on only 65.6% of all invoices, including photos, because of ₹. Low CER does not mean usable fields.

**Confidence.** Averages for right and wrong boxes, without clean-up:

| Engine | Right | Wrong | Wrong boxes at 0.9 or higher |
|---|---:|---:|---:|
| Tesseract | 0.94 | 0.53 | 61 of 487 (13%) |
| EasyOCR | 0.88 | 0.63 | 185 of 998 (19%) |
| PaddleOCR | 0.99 | 0.89 | 258 of 377 (68%) |

PaddleOCR is overconfident. It returned "734,791.68" for ₹34,791.68 with a confidence of 0.93 (`invoice_006`). A review threshold of 0.9 would let most of its errors through. Boxes also differ in size between engines (words for Tesseract, lines for PaddleOCR), so the counts are not directly comparable.

Annotated images of the worst pages are in [`results/failures`](../results/failures/README.md).

## 7. Efficiency and recommendation

| Use case | Choice | Evidence |
|---|---|---|
| English or Hindi, any quality | PaddleOCR, no clean-up | 0.94% CER on 128 English pages and 0.81% on 24 Hindi pages, 755 ms overall median |
| Clean scans, including Kannada | Tesseract, no clean-up | 0.35% CER on 128 clean pages, 383 ms, 4 to 8 MB of models |
| Kannada phone photos | EasyOCR, no clean-up | 5.53% CER, against 24.90% for PaddleOCR and 35.83% for Tesseract; only 8 pages, about 4 s per page |
| Totals printed with ₹ | none of them alone | add an arithmetic check: subtotal plus tax equals total |

Do not add clean-up by default. For PaddleOCR, no pipeline gave a clear overall gain and two made it worse. Clean-up should respond to a measured problem: upscale when the resolution is low, threshold for Tesseract when there is a shadow, deskew when the page is tilted.

## 8. Limitations

- Synthetic pages only, one font family, 16 sentences per Indic language, no handwriting.
- Six pages per kind of damage, at three strengths. Large effects are visible, small ones are not.
- The field rules were written on development pages that share layouts with the evaluation pages. Unseen layouts would score lower.
- CER counts Unicode code points. One visible Hindi or Kannada letter can be several of them, so comparing CER between languages is only approximate.
- Default settings for every engine. Tuning could change the order.
- Latency was measured on one shared cloud machine. The ablation ran at a different time from the main run, so its timings are not quoted.
- The Hindi and Kannada sentences have not been reviewed by a native reader.

## 9. Decisions and trade-offs

- **Synthetic data over scraped data.** It gives exact labels, no privacy risk and controlled damage, at the cost of realism.
- **Pooled rates over the mean of page rates.** A short receipt should not weigh as much as a full page.
- **One shared reading order.** It removes one difference between engines, but it assumes a single column.
- **Rules over a language model for fields.** They are free, repeatable and explain their result. They do not generalise to new layouts.
- **Frozen pipelines.** The white border problem was reported and not fixed, to keep the evaluation set honest.
- **Bilingual pages only.** EasyOCR and PaddleOCR load one Indic script at a time, so pages mix English with one of them.

## 10. Next experiments

1. Collect about 100 real, printed, consented pages without personal data, and see if the ranking holds.
2. Fine-tune a small Kannada recogniser and add training lines with ₹. Split by sentence and font to avoid leakage.
3. Test a border in the page's own colour on development pages, then on new evaluation pages.
4. Choose clean-up per page from measured skew, brightness and resolution.
5. Export a recogniser to ONNX, quantise it, and measure the loss in accuracy and the gain in speed.
