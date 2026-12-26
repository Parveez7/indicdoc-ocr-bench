"""Measure single preprocessing steps, to explain which part of a pipeline matters.

Runs each step alone on the phone_photo slice, and upscale_2x on every slice. The
"none" baseline is reused from the main benchmark, so run that first.

    python scripts/run_ablation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicdoc.benchmark import load_dataset, read_predictions, recognise, score_all, write_predictions  # noqa: E402
from indicdoc.engines import ENGINES  # noqa: E402

PHOTO_STEPS = ["deskew", "upscale_2x", "denoise", "clahe", "adaptive_threshold"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--engines", default=",".join(ENGINES))
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    dataset, out = load_dataset(args.dataset), args.results / "ablation"
    skipped: dict[str, str] = {}
    for name in args.engines.split(","):
        source = args.results / "predictions" / f"{name}.jsonl.gz"
        target = out / "predictions" / f"{name}.jsonl.gz"
        header, rows = read_predictions(source)
        if not rows:
            skipped[name] = "no main benchmark results"
            print(f"WARNING: skipping {name}: run scripts/run_benchmark.py first", file=sys.stderr)
            continue
        if not target.exists():
            write_predictions(target, header, [r for r in rows if r["preprocessing"] == "none"])
        for steps, slices in ((PHOTO_STEPS, ["phone_photo"]), (["upscale_2x"], None)):
            reason = recognise(dataset, args.dataset, name, steps, out, slices)
            if reason:
                skipped[name] = reason
                print(f"WARNING: skipping {name}: {reason}", file=sys.stderr)
                break
    summary = score_all(dataset, out, skipped)
    print(f"\n{'engine':10s} {'step':20s} {'n':>4s} {'CER change':>11s}  95% interval")
    for r in summary["preprocessing_effect_per_slice"]:
        if r["slice"] == "phone_photo":
            print(
                f"{r['engine']:10s} {r['preprocessing']:20s} {r['n']:4d} {r['cer_change']:+11.2f}  [{r['low']:+.2f}, {r['high']:+.2f}] {r['verdict']}"
            )


if __name__ == "__main__":
    main()
