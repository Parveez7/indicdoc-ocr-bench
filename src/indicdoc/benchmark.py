"""Run engines over the dataset, score the output and aggregate it.

Recognition and scoring are separate. Raw boxes go to ``predictions/<engine>.jsonl.gz``
and every score is computed from that file, so metrics, tables and charts can be
rebuilt in seconds without running OCR again.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import platform
import sys
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import metrics
from .engines import ENGINES, Box, EngineUnavailable, UnsupportedLanguages
from .fields import extract_fields
from .pipeline import run_page
from .preprocessing import resolve
from .reading_order import group_lines, lines_to_text

Row = dict[str, Any]


def machine_specs() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        names = [x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    try:
        import psutil

        ram: float | None = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        ram = None
    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "ram_gb": ram,
        "os": platform.system(),
        "python": platform.python_version(),
        "gpu_used": os.getenv("INDICDOC_GPU") == "1",
    }


def load_dataset(folder: Path) -> dict[str, Any]:
    path = folder / "metadata.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python data/generate_dataset.py --out {folder}")
    return json.loads(path.read_text(encoding="utf-8"))


def _pack(lines: list[list[Box]]) -> list:
    """Store a box as [x0, y0, x1, y1, text, confidence]."""
    return [
        [
            [*(round(v) for v in (b.x_min, b.y_min, b.x_max, b.y_max)), b.text, b.confidence and round(b.confidence, 3)]
            for b in line
        ]
        for line in lines
    ]


def unpack_lines(packed: list) -> list[list[Box]]:
    return [[Box(*box) for box in line] for line in packed]


def read_predictions(path: Path) -> tuple[dict[str, Any], list[Row]]:
    if not path.exists():
        return {}, []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header, *rows = [json.loads(line) for line in handle]
    return header, rows


def write_predictions(path: Path, header: dict[str, Any], rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    # mtime=0 keeps the file identical when its content is identical.
    with open(temporary, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as handle:
        for item in (header, *rows):
            handle.write((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    temporary.replace(path)


def recognise(
    dataset: dict[str, Any],
    folder: Path,
    engine_name: str,
    pipelines: list[str],
    out: Path,
    slices: list[str] | None = None,
    fresh: bool = False,
) -> str | None:
    """Run one engine and save its predictions. Returns a reason if it was skipped."""
    engine = ENGINES[engine_name]()
    status = engine.availability()
    if not status.available:
        return status.reason
    documents = [d for d in dataset["documents"] if not slices or d["slice"] in slices]
    path = out / "predictions" / f"{engine_name}.jsonl.gz"
    identity = {"dataset_hash": dataset["content_hash"], "engine": engine_name, "version": engine.version()}
    header, rows = read_predictions(path)
    if fresh or any(header.get(key) != value for key, value in identity.items()):
        header, rows = dict(identity), []
    done = {(r["id"], r["preprocessing"]) for r in rows}

    language_sets = sorted({tuple(d["languages"]) for d in documents})
    try:
        for languages in language_sets:
            engine.warm_up(list(languages))
    except EngineUnavailable as error:
        return str(error)
    header["machine"] = machine_specs()
    header["model_files_mb"] = {"+".join(ls): engine.model_files_mb(list(ls)) for ls in language_sets}

    todo = [(d, p) for d in documents for p in pipelines if (d["id"], p) not in done]
    print(f"{engine_name}: {len(todo)} runs to do, {len(done)} already saved", flush=True)
    for count, (document, pipeline) in enumerate(todo, 1):
        image = cv2.imread(str(folder / document["image"]))
        try:
            page = run_page(engine, image, document["languages"], pipeline)
        except UnsupportedLanguages as error:
            print(f"  skipped {document['id']}: {error}", file=sys.stderr)
            continue
        rows.append(
            {
                "id": document["id"],
                "preprocessing": pipeline,
                "preprocess_ms": round(page.preprocess_ms, 1),
                "ocr_ms": round(page.ocr_ms, 1),
                "lines": _pack(page.lines),
            }
        )
        if count % 25 == 0 or count == len(todo):
            write_predictions(path, header, rows)
            print(f"  {engine_name}: {count}/{len(todo)}", flush=True)
    if not todo:
        write_predictions(path, header, rows)
    return None


CONFIDENT = 0.9  # a wrong box at or above this confidence would pass a typical review threshold
TOTAL_FIELD = {"invoice": "total_amount", "receipt": "total"}


def printed_currency(text: str) -> str:
    return "\u20b9" if "\u20b9" in text else "Rs."


def score(document: dict[str, Any], prediction: Row, engine: str) -> Row:
    """Compute every metric for one page and one pipeline."""
    lines = unpack_lines(prediction["lines"])
    text = lines_to_text(lines)
    chars = metrics.char_errors(document["text"], text)
    letters = metrics.char_errors(document["text"], text, keep_punctuation=False)
    words = metrics.word_errors(document["text"], text)
    found = extract_fields(lines, document["doc_type"]) if document["fields"] else {}
    fields = metrics.score_fields(document["fields"], {k: v.value for k, v in found.items()})
    boxes = [box for line in lines for box in line]
    right = [
        b.confidence for b in boxes if b.confidence is not None and metrics.box_is_correct(b.text, document["text"])
    ]
    wrong = [
        b.confidence for b in boxes if b.confidence is not None and not metrics.box_is_correct(b.text, document["text"])
    ]
    return {
        "image_id": document["id"],
        "slice": document["slice"],
        "doc_type": document["doc_type"],
        "languages": "+".join(document["languages"]),
        "degradation": document["degradation"],
        "level": document["level"],
        "engine": engine,
        "preprocessing": prediction["preprocessing"],
        "cer": round(chars.rate, 5),
        "cer_no_punctuation": round(letters.rate, 5),
        "wer": round(words.rate, 5),
        "field_accuracy": round(sum(fields.values()) / len(fields), 4) if fields else "",
        "latency_ms": round(prediction["preprocess_ms"] + prediction["ocr_ms"], 1),
        "preprocess_ms": prediction["preprocess_ms"],
        "ocr_ms": prediction["ocr_ms"],
        "char_edits": chars.edits,
        "char_count": chars.reference,
        "char_edits_no_punctuation": letters.edits,
        "char_count_no_punctuation": letters.reference,
        "word_edits": words.edits,
        "word_count": words.reference,
        "fields_correct": sum(fields.values()),
        "fields_total": len(fields),
        "boxes_correct": len(right),
        "boxes_wrong": len(wrong),
        "boxes_wrong_confident": sum(c >= CONFIDENT for c in wrong),
        "confidence_correct_sum": round(sum(right), 3),
        "confidence_wrong_sum": round(sum(wrong), 3),
        "currency": printed_currency(document["text"]) if document["doc_type"] in TOTAL_FIELD else "",
        "rupee_sign_read": int("\u20b9" in text),
        "fields": json.dumps(fields),
    }


def _group(rows: Iterable[Row], keys: list[str]) -> dict[tuple, list[Row]]:
    groups: dict[tuple, list[Row]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def _column(rows: list[Row], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows])


def aggregate(rows: list[Row]) -> dict[str, Any]:
    """Pool one group of pages. Every rate comes with the number of pages behind it."""
    edits, reference = _column(rows, "char_edits"), _column(rows, "char_count")
    latency = _column(rows, "latency_ms")
    low, high = metrics.bootstrap_interval(edits, reference)
    fields = int(_column(rows, "fields_total").sum())
    right, wrong = int(_column(rows, "boxes_correct").sum()), int(_column(rows, "boxes_wrong").sum())

    def percent(value: float) -> float:
        return round(100 * value, 2)

    return {
        "n": len(rows),
        "cer": percent(metrics.pooled_rate(edits, reference)),
        "cer_low": percent(low),
        "cer_high": percent(high),
        "cer_median_page": percent(float(np.median(edits / reference))),
        "cer_no_punctuation": percent(
            metrics.pooled_rate(_column(rows, "char_edits_no_punctuation"), _column(rows, "char_count_no_punctuation"))
        ),
        "wer": percent(metrics.pooled_rate(_column(rows, "word_edits"), _column(rows, "word_count"))),
        "field_accuracy": percent(_column(rows, "fields_correct").sum() / fields) if fields else None,
        "n_fields": fields,
        "latency_median_ms": round(float(np.median(latency))),
        "latency_p95_ms": round(float(np.percentile(latency, 95))),
        "preprocess_median_ms": round(float(np.median(_column(rows, "preprocess_ms"))), 1),
        "confidence_when_correct": round(_column(rows, "confidence_correct_sum").sum() / right, 3) if right else None,
        "confidence_when_wrong": round(_column(rows, "confidence_wrong_sum").sum() / wrong, 3) if wrong else None,
        "boxes_correct": right,
        "boxes_wrong": wrong,
        "boxes_wrong_confident": int(_column(rows, "boxes_wrong_confident").sum()),
    }


def preprocessing_effects(rows: list[Row], keys: list[str], against: str = "none") -> list[Row]:
    """Change in CER (percentage points) against another pipeline on the same pages."""
    effects = []
    for group, members in _group(rows, ["engine", *keys]).items():
        by_pipeline = _group(members, ["preprocessing"])
        baseline = {r["image_id"]: r for r in by_pipeline.get((against,), [])}
        for (pipeline,), treated in by_pipeline.items():
            pairs = [(r, baseline[r["image_id"]]) for r in treated if r["image_id"] in baseline]
            if pipeline == against or not pairs:
                continue
            after, before = [p[0] for p in pairs], [p[1] for p in pairs]
            delta, low, high = metrics.paired_difference(
                _column(after, "char_edits"), _column(before, "char_edits"), _column(after, "char_count")
            )
            verdict = "helps" if high < 0 else "hurts" if low > 0 else "unclear"
            effects.append(
                dict(zip(["engine", *keys], group))
                | {
                    "preprocessing": pipeline,
                    "n": len(pairs),
                    "cer_change": round(100 * delta, 2),
                    "low": round(100 * low, 2),
                    "high": round(100 * high, 2),
                    "verdict": verdict,
                }
            )
    return effects


def pareto_front(points: list[Row]) -> list[str]:
    """Combinations that no other combination beats on both CER and median latency."""
    front = []
    for p in points:
        beaten = any(
            q["cer"] <= p["cer"]
            and q["latency_median_ms"] <= p["latency_median_ms"]
            and (q["cer"], q["latency_median_ms"]) != (p["cer"], p["latency_median_ms"])
            for q in points
        )
        if not beaten:
            front.append(f"{p['engine']}/{p['preprocessing']}")
    return front


def closest_rival(rows: list[Row], overall: list[Row]) -> dict[str, Any] | None:
    """Compare the best combination with the best one of any other engine, page by page."""
    ranked = sorted(overall, key=lambda r: r["cer"])
    first = ranked[0]
    second = next((r for r in ranked if r["engine"] != first["engine"]), None)
    if second is None:
        return None
    groups = _group(rows, ["engine", "preprocessing"])
    best, rival = (
        sorted(groups[r["engine"], r["preprocessing"]], key=lambda x: x["image_id"]) for r in (first, second)
    )
    if [r["image_id"] for r in best] != [r["image_id"] for r in rival]:
        return None
    delta, low, high = metrics.paired_difference(
        _column(rival, "char_edits"), _column(best, "char_edits"), _column(best, "char_count")
    )
    keep = ("engine", "preprocessing", "cer", "latency_median_ms")
    return {
        "best": {k: first[k] for k in keep},
        "rival": {k: second[k] for k in keep},
        "n": len(best),
        "cer_difference": round(100 * delta, 2),
        "low": round(100 * low, 2),
        "high": round(100 * high, 2),
        "separable": bool(low > 0 or high < 0),
    }


def totals_by_currency(rows: list[Row]) -> list[Row]:
    """How often the total is right on clean pages, by the currency symbol printed before it."""
    clean = [r for r in rows if r["currency"] and r["slice"] != "phone_photo"]
    return [
        {
            "engine": engine,
            "preprocessing": pipeline,
            "currency": currency,
            "n": len(members),
            "totals_right": sum(json.loads(m["fields"])[TOTAL_FIELD[m["doc_type"]]] for m in members),
            "pages_with_rupee_sign_read": sum(m["rupee_sign_read"] for m in members),
        }
        for (engine, pipeline, currency), members in _group(clean, ["engine", "preprocessing", "currency"]).items()
    ]


def field_rule_ceiling(dataset: dict[str, Any]) -> dict[str, Any]:
    """Field accuracy when the rules read perfect text. Separates rule errors from OCR errors."""
    correct = total = 0
    for document in dataset["documents"]:
        if document["fields"] and "boxes" in document:
            lines = group_lines([Box(*b["box"], b["text"]) for b in document["boxes"]])
            found = extract_fields(lines, document["doc_type"])
            scores = metrics.score_fields(document["fields"], {k: v.value for k, v in found.items()})
            correct, total = correct + sum(scores.values()), total + len(scores)
    return {"accuracy": round(100 * correct / total, 2) if total else None, "n_fields": total}


def summarise(rows: list[Row], dataset: dict[str, Any], engines: dict[str, Any]) -> dict[str, Any]:
    def table(keys: list[str], subset: Iterable[Row] | None = None) -> list[Row]:
        groups = _group(rows if subset is None else subset, keys)
        return [dict(zip(keys, group)) | aggregate(members) for group, members in groups.items()]

    photos = [r for r in rows if r["slice"] == "phone_photo"]
    clean = [r for r in rows if r["slice"] != "phone_photo"]
    overall = table(["engine", "preprocessing"])
    per_slice = table(["slice", "engine", "preprocessing"])
    best = {}
    for (name,), members in _group(per_slice, ["slice"]).items():
        winner = min(members, key=lambda m: m["cer"])
        best[name] = {
            k: winner[k] for k in ("engine", "preprocessing", "cer", "cer_low", "cer_high", "n", "latency_median_ms")
        }

    field_rows = []
    for (engine, pipeline, kind), members in _group(
        [r for r in rows if r["fields_total"]], ["engine", "preprocessing", "doc_type"]
    ).items():
        parsed = [json.loads(m["fields"]) for m in members]
        for name in parsed[0]:
            hits = [p[name] for p in parsed]
            field_rows.append(
                {"engine": engine, "preprocessing": pipeline, "doc_type": kind, "field": name}
                | {"n": len(hits), "accuracy": round(100 * sum(hits) / len(hits), 1)}
            )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {k: dataset[k] for k in ("name", "version", "seed", "content_hash", "counts")}
        | {"images": len(dataset["documents"])},
        "engines": engines,
        "pipelines": {p: resolve(p) for p in dict.fromkeys(r["preprocessing"] for r in rows)},
        "normalisation": "Unicode NFC, whitespace collapsed, punctuation kept",
        "overall": overall,
        "pareto_front": pareto_front(overall),
        "per_slice": per_slice,
        "best_per_slice": best,
        "clean_pages": table(["engine", "preprocessing"], clean),
        "per_language": table(["languages", "engine", "preprocessing"]),
        "per_language_clean": table(["languages", "engine", "preprocessing"], clean),
        "per_language_photo": table(["languages", "engine", "preprocessing"], photos),
        "per_degradation": table(["degradation", "engine", "preprocessing"], photos),
        "preprocessing_effect": preprocessing_effects(rows, []),
        "preprocessing_effect_per_slice": preprocessing_effects(rows, ["slice"]),
        "preprocessing_effect_per_degradation": preprocessing_effects(photos, ["degradation"]),
        "thresholding_effect": [
            {"pages": name} | effect
            for name, subset in (("all", rows), ("clean", clean), ("phone_photo", photos))
            for effect in preprocessing_effects(subset, [], against="full_no_threshold")
            if effect["preprocessing"] == "full"
        ],
        "closest_rival": closest_rival(rows, overall),
        "totals_by_currency": totals_by_currency(rows),
        "fields": field_rows,
        "field_rule_ceiling": field_rule_ceiling(dataset),
    }


def score_all(dataset: dict[str, Any], out: Path, skipped: dict[str, str], log: Callable[[str], None] = print) -> Row:
    """Score every saved prediction, then write the CSV and the summary JSON."""
    documents = {d["id"]: d for d in dataset["documents"]}
    rows: list[Row] = []
    engines: dict[str, Any] = {name: {"available": False, "reason": reason} for name, reason in skipped.items()}
    for name in ENGINES:
        header, predictions = read_predictions(out / "predictions" / f"{name}.jsonl.gz")
        if name in skipped or not predictions:
            continue
        if header["dataset_hash"] != dataset["content_hash"]:
            log(f"Ignoring {name}: its predictions belong to a different dataset")
            continue
        order = {doc_id: i for i, doc_id in enumerate(documents)}
        predictions.sort(key=lambda p: order[p["id"]])
        rows += [score(documents[p["id"]], p, name) for p in predictions]
        engines[name] = {"available": True} | {k: header[k] for k in ("version", "machine", "model_files_mb")}
    if not rows:
        raise SystemExit("No engine produced results. Install at least one, for example Tesseract.")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "benchmark_results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows, dataset, engines)
    (out / "benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
