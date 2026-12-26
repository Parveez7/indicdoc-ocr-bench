# Architecture

```mermaid
flowchart LR
  subgraph Dataset
    C[Text corpus] --> R[Page renderer]
    R --> D[Photo effects]
    R --> G[Ground truth]
  end
  D --> P[Preprocessing]
  P --> E{Engine adapter}
  E --> T[Tesseract]
  E --> Y[EasyOCR]
  E --> L[PaddleOCR]
  T & Y & L --> O[Reading order]
  O --> S[(Saved predictions)]
  S --> M[CER, WER, confidence]
  S --> F[Field rules]
  G --> M
  G --> F
  M & F --> B[CSV, summary, charts, failures]
  O --> A[FastAPI] --> W[Web demo]
  B --> W
```

## Modules

| File | Job |
|---|---|
| `src/indicdoc/synth/` | corpus, page renderer, photo effects |
| `src/indicdoc/engines/` | one adapter per engine behind the `OCREngine` protocol |
| `src/indicdoc/preprocessing.py` | image steps, named pipelines, skew estimate, coordinate mapping |
| `src/indicdoc/reading_order.py` | groups boxes into lines |
| `src/indicdoc/pipeline.py` | runs one page from image to ordered text |
| `src/indicdoc/fields.py` | field rules for invoices, forms and receipts |
| `src/indicdoc/metrics.py` | CER, WER, field match, bootstrap intervals |
| `src/indicdoc/benchmark.py` | runs, saves, scores and aggregates |
| `app/main.py` | API |
| `app/static/` | web page, no framework and no build step |

The benchmark and the API both call `pipeline.run_page`, so the demo runs the same code that produced the published numbers.

## Decisions worth knowing

**Predictions are stored, scores are derived.** OCR takes over an hour for all three engines. Scoring takes seconds. The runner saves raw boxes to `results/predictions/`, and every table and chart is computed from them. A new metric does not need a new OCR run, and an interrupted run continues where it stopped.

**All engines share one reading-order step.** Tesseract returns words, EasyOCR and PaddleOCR return longer pieces, and each has its own ordering. Grouping all of them with the same rule keeps layout differences out of the recognition scores. The step first undoes the page tilt, because a 6 degree tilt moves the end of a line down by several lines.

**Every preprocessing step returns its coordinate change.** OCR may run on an image that was enlarged, rotated and padded. Multiplying the steps' matrices and inverting the result puts the boxes back on the original photo.

**Engines run with their defaults.** Tuning one engine more than another would bias the comparison, and tuning any of them on the evaluation set would invalidate it. PaddleOCR's page-orientation, unwarping and line-orientation models are switched off, so that each engine does the same job.

**Models load before timing starts.** Latency covers preprocessing and OCR. For Tesseract it includes starting the program, since `pytesseract` does that for every page.

## Adding an engine

1. Write a class with the methods of `OCREngine` in `engines/base.py`.
2. Add it to `ENGINES` in `engines/__init__.py`.

The runner, API and demo pick it up from there. Give it a display name and colour in `scripts/make_charts.py` and `app/static/results.js`.

## Two ways to deploy

| | Full demo | Static demo |
|---|---|---|
| Runs on | any server with Python (see `Dockerfile`) | Vercel or any static host |
| Uploads | all three engines, preprocessing, field rules | Tesseract in the visitor's browser |
| Sample pages | live, or recorded results | recorded results from the benchmark |

EasyOCR and PaddleOCR do not fit in a Vercel function: PyTorch alone is larger than the size limit. The static page can still use a full backend hosted elsewhere. Set `apiBase` in `app/static/config.js`, and set `INDICDOC_ALLOWED_ORIGINS` on the server to the address of the page.
