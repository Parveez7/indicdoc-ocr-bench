"""Run the benchmark and write every result artefact.

    python scripts/run_benchmark.py                       # all engines, all pipelines
    python scripts/run_benchmark.py --engines tesseract   # one engine; saved results of others are kept
    python scripts/run_benchmark.py --score-only          # rebuild tables, charts and failures only

Finished pages are saved as the run goes, so an interrupted run continues where it
stopped. Use --fresh to measure everything again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import export_failures  # noqa: E402
import make_charts  # noqa: E402

from indicdoc.benchmark import load_dataset, recognise, score_all  # noqa: E402
from indicdoc.engines import ENGINES  # noqa: E402
from indicdoc.preprocessing import PIPELINES, resolve  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--engines", default=",".join(ENGINES))
    parser.add_argument(
        "--preprocessing",
        default=",".join(PIPELINES),
        help="pipeline names, or steps joined with + such as deskew+clahe",
    )
    parser.add_argument("--slices", help="comma-separated subset of slices")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--fresh", action="store_true", help="ignore saved predictions")
    parser.add_argument("--score-only", action="store_true", help="do not run OCR")
    parser.add_argument("--no-charts", action="store_true", help="write only the CSV and the summary")
    args = parser.parse_args()

    names, pipelines = args.engines.split(","), args.preprocessing.split(",")
    unknown = [name for name in names if name not in ENGINES]
    if unknown:
        parser.error(f"unknown engines {unknown}; choose from {list(ENGINES)}")
    for pipeline in pipelines:
        resolve(pipeline)

    dataset = load_dataset(args.dataset)
    skipped: dict[str, str] = {}
    if not args.score_only:
        for name in names:
            slices = args.slices.split(",") if args.slices else None
            reason = recognise(dataset, args.dataset, name, pipelines, args.out, slices, args.fresh)
            if reason:
                skipped[name] = reason
                print(f"WARNING: skipping {name}: {reason}", file=sys.stderr)
    summary = score_all(dataset, args.out, skipped)
    if not args.no_charts:
        make_charts.main(args.out)
        export_failures.main(args.dataset, args.out)

    print(
        f"\n{'engine':10s} {'preprocessing':18s} {'n':>4s} {'CER %':>7s} {'WER %':>7s} {'fields %':>9s} {'median ms':>10s}"
    )
    for r in sorted(summary["overall"], key=lambda r: r["cer"]):
        fields = "-" if r["field_accuracy"] is None else f"{r['field_accuracy']:.1f}"
        print(
            f"{r['engine']:10s} {r['preprocessing']:18s} {r['n']:4d} {r['cer']:7.2f} {r['wer']:7.2f} "
            f"{fields:>9s} {r['latency_median_ms']:10d}"
        )
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
