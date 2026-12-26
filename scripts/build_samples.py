"""Copy a few evaluation pages into data/samples for the demo.

Each sample carries its ground truth and the output every pipeline produced during
the benchmark. The static version of the demo shows those recorded results.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicdoc.benchmark import load_dataset, read_predictions, unpack_lines  # noqa: E402
from indicdoc.engines import ENGINES  # noqa: E402
from indicdoc.fields import extract_fields  # noqa: E402
from indicdoc.metrics import cer  # noqa: E402
from indicdoc.preprocessing import PIPELINES  # noqa: E402
from indicdoc.reading_order import lines_to_text  # noqa: E402

# Picked for variety of type, script and condition, not for good or bad scores.
SAMPLES = {
    "photo_tilt": "Tilted photo of a form",
    "photo_combined": "Tilted, shadowed page in Kannada and English",
    "invoice": "Clean GST-style invoice",
    "mixed_indic_hi": "Hindi and English notice",
    "photo_shadow": "Receipt under a hard shadow",
    "mixed_indic_kn": "Kannada and English notice",
    "photo_low_light": "English notice in low light",
    "receipt": "Clean shop receipt",
}
PHOTO_TYPES = {
    "photo_combined": "mixed_indic_kn",
    "photo_tilt": "form",
    "photo_shadow": "receipt",
    "photo_low_light": "printed_english",
}


def main() -> None:
    folder = ROOT / "data" / "eval"
    documents = load_dataset(folder)["documents"]
    recorded: dict[str, dict[tuple[str, str], dict]] = {}
    for engine in ENGINES:
        for row in read_predictions(ROOT / "results" / "predictions" / f"{engine}.jsonl.gz")[1]:
            if row["preprocessing"] in PIPELINES:
                recorded.setdefault(row["id"], {})[(engine, row["preprocessing"])] = row

    out = ROOT / "data" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.*"):
        old.unlink()
    samples = []
    for key, title in SAMPLES.items():
        prefix = f"{key}_{PHOTO_TYPES[key]}" if key in PHOTO_TYPES else key
        document = next(d for d in documents if d["id"].startswith(prefix))
        name = Path(document["image"]).name
        shutil.copy(folder / document["image"], out / name)
        results = []
        for (engine, pipeline), row in recorded.get(document["id"], {}).items():
            lines = unpack_lines(row["lines"])
            text = lines_to_text(lines)
            found = extract_fields(lines, document["doc_type"]) if document["fields"] else {}
            results.append(
                {
                    "engine": engine,
                    "preprocessing": pipeline,
                    "text": text,
                    "cer": round(100 * cer(document["text"], text), 1),
                    "latency_ms": round(row["preprocess_ms"] + row["ocr_ms"]),
                    "boxes": [
                        {
                            "polygon": [[round(x), round(y)] for x, y in b.corners],
                            "text": b.text,
                            "confidence": b.confidence,
                        }
                        for line in lines
                        for b in line
                    ],
                    "fields": {k: vars(v) for k, v in found.items()},
                }
            )
        samples.append(
            {k: document[k] for k in ("id", "slice", "doc_type", "languages", "degradation", "level", "text", "fields")}
            | {
                "title": title,
                "image": name,
                "width": document["width"],
                "height": document["height"],
                "results": results,
            }
        )
    path = out / "samples.json"
    path.write_text(json.dumps(samples, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(samples)} samples to {out} ({path.stat().st_size // 1024} KB of results)")


if __name__ == "__main__":
    main()
