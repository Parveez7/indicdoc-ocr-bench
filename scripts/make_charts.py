"""Draw the result charts from benchmark_summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ENGINE_NAMES = {"tesseract": "Tesseract", "easyocr": "EasyOCR", "paddleocr": "PaddleOCR"}
# First three slots of a palette checked for colour-blind separation on white.
ENGINE_COLOURS = {"tesseract": "#257de0", "easyocr": "#f47230", "paddleocr": "#00b894"}
PIPELINE_NAMES = {"none": "None", "basic": "Basic", "full": "Full", "full_no_threshold": "Full, no threshold"}
PIPELINE_MARKERS = {"none": "o", "basic": "s", "full": "^", "full_no_threshold": "D"}
SLICE_NAMES = {
    "printed_english": "Printed English",
    "mixed_indic": "Mixed Indic",
    "invoice": "Invoice",
    "form": "Form",
    "receipt": "Receipt",
    "phone_photo": "Phone photo",
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _lookup(rows: list[dict], *keys: str) -> dict[tuple, dict]:
    return {tuple(r[k] for k in keys): r for r in rows}


def _title(axis: plt.Axes, title: str, subtitle: str) -> None:
    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=26)
    axis.text(0, 1.03, subtitle, transform=axis.transAxes, color=MUTED, fontsize=9)


def _used(summary: dict) -> tuple[list[str], list[str]]:
    engines = [e for e in ENGINE_NAMES if any(r["engine"] == e for r in summary["overall"])]
    pipelines = [p for p in PIPELINE_NAMES if any(r["preprocessing"] == p for r in summary["overall"])]
    return engines, pipelines


def cer_bars(summary: dict, out: Path) -> None:
    engines, pipelines = _used(summary)
    data = _lookup(summary["overall"], "engine", "preprocessing")
    figure, axis = plt.subplots(figsize=(8.5, 4.4))
    width = 0.8 / len(engines)
    for i, engine in enumerate(engines):
        for j, pipeline in enumerate(pipelines):
            row = data.get((engine, pipeline))
            if not row:
                continue
            x = j + (i - (len(engines) - 1) / 2) * width
            label = ENGINE_NAMES[engine] if j == 0 else None
            axis.bar(x, row["cer"], width * 0.9, color=ENGINE_COLOURS[engine], label=label)
            spread = [[row["cer"] - row["cer_low"]], [row["cer_high"] - row["cer"]]]
            axis.errorbar(x, row["cer"], yerr=spread, color=INK, linewidth=1, capsize=2.5)
            axis.text(x, row["cer_high"] + 0.4, f"{row['cer']:.1f}", ha="center", fontsize=8.5)
    axis.set_xticks(range(len(pipelines)), [PIPELINE_NAMES[p] for p in pipelines])
    axis.set_ylabel("Character error rate (%)")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, ncols=3, loc="upper left")
    axis.set_ylim(0, max(r["cer_high"] for r in summary["overall"]) * 1.22)
    n = summary["overall"][0]["n"]
    _title(
        axis,
        "Character error rate by engine and preprocessing",
        f"Lower is better. n = {n} pages per bar; lines show 95% bootstrap intervals.",
    )
    figure.savefig(out / "cer_by_engine_preprocessing.png")
    plt.close(figure)


def accuracy_latency(summary: dict, out: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    for row in summary["overall"]:
        if row["preprocessing"] not in PIPELINE_MARKERS:
            continue
        axis.scatter(
            row["latency_median_ms"], row["cer"], s=95, zorder=3, edgecolor="white", linewidth=1.5,
            color=ENGINE_COLOURS[row["engine"]], marker=PIPELINE_MARKERS[row["preprocessing"]],
        )  # fmt: skip
    front = sorted(
        (r for r in summary["overall"] if f"{r['engine']}/{r['preprocessing']}" in summary["pareto_front"]),
        key=lambda r: r["latency_median_ms"],
    )
    axis.plot(
        [r["latency_median_ms"] for r in front],
        [r["cer"] for r in front],
        color=MUTED,
        linewidth=1,
        linestyle="--",
        zorder=2,
    )
    engines, pipelines = _used(summary)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ENGINE_COLOURS[e], markersize=8, label=ENGINE_NAMES[e])
        for e in engines
    ]
    handles += [
        plt.Line2D([], [], marker=PIPELINE_MARKERS[p], linestyle="", color=MUTED, markersize=7, label=PIPELINE_NAMES[p])
        for p in pipelines
    ]
    if len(front) > 1:
        handles.append(plt.Line2D([], [], color=MUTED, linestyle="--", linewidth=1, label="Best trade-offs"))
    axis.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    axis.set_xscale("log")
    ticks = [t for t in (200, 300, 500, 1000, 2000, 3000, 5000, 10000) if axis.get_xlim()[0] <= t <= axis.get_xlim()[1]]
    axis.set_xticks(ticks, [f"{t:,}" for t in ticks])
    axis.minorticks_off()
    axis.set_ylim(bottom=0)
    axis.set_xlabel("Median latency per page (ms, log scale)")
    axis.set_ylabel("Character error rate (%)")
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    _title(
        axis,
        "Accuracy against latency",
        "Lower left is better. Latency depends on the machine; see benchmark_summary.json.",
    )
    figure.savefig(out / "accuracy_vs_latency.png")
    plt.close(figure)


def heatmap(summary: dict, rows: list[dict], key: str, names: dict[str, str], title: str, path: Path) -> None:
    engines, pipelines = _used(summary)
    data = _lookup(rows, key, "engine", "preprocessing")
    columns = [(e, p) for e in engines for p in pipelines]
    grid = np.array([[data[(k, *c)]["cer"] if (k, *c) in data else np.nan for c in columns] for k in names])
    figure, axis = plt.subplots(figsize=(1.6 + 0.82 * len(columns), 1.6 + 0.5 * len(names)))
    limit = 60.0
    image = axis.imshow(np.sqrt(np.minimum(grid, limit)), cmap=BLUES, aspect="auto", vmin=0, vmax=np.sqrt(limit))
    for i, line in enumerate(grid):
        for j, value in enumerate(line):
            if np.isnan(value):
                continue
            best = value == np.nanmin(line)
            colour = "white" if value > 14 else INK
            axis.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=9.5,
                color=colour,
                fontweight="bold" if best else "normal",
            )
            if best:
                axis.add_patch(
                    plt.Rectangle((j - 0.46, i - 0.44), 0.92, 0.88, fill=False, edgecolor=INK, linewidth=1.6)
                )
    short = {"none": "None", "basic": "Basic", "full": "Full", "full_no_threshold": "Full,\nno thr."}
    axis.set_xticks(range(len(columns)), [short[p] for _, p in columns], fontsize=8.5)
    counts = {k: next((r["n"] for r in rows if r[key] == k), 0) for k in names}
    axis.set_yticks(range(len(names)), [f"{label} (n={counts[k]})" for k, label in names.items()])
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for i, engine in enumerate(engines):
        middle = i * len(pipelines) + (len(pipelines) - 1) / 2
        axis.text(middle, len(names) - 0.5 + 0.95, ENGINE_NAMES[engine], ha="center", va="top", fontweight="bold")
        if i:
            axis.axvline(i * len(pipelines) - 0.5, color="white", linewidth=4)
    bar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02, ticks=[np.sqrt(t) for t in (0, 5, 15, 30, 60)])
    bar.ax.set_yticklabels(["0", "5", "15", "30", "60+"])
    bar.outline.set_visible(False)
    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=26)
    axis.text(
        0,
        1.03,
        "Character error rate (%). The box marks the best pipeline in each row.",
        transform=axis.transAxes,
        color=MUTED,
        fontsize=9,
    )
    figure.savefig(path)
    plt.close(figure)


def confidence(summary: dict, out: Path) -> None:
    """Mean confidence of right and wrong boxes, without preprocessing."""
    rows = [r for r in summary["overall"] if r["preprocessing"] == "none" and r["confidence_when_wrong"] is not None]
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(8.5, 0.9 + 0.75 * len(rows)))
    for i, row in enumerate(rows):
        right, wrong = row["confidence_when_correct"], row["confidence_when_wrong"]
        axis.plot([wrong, right], [i, i], color=GRID, linewidth=5, zorder=1, solid_capstyle="round")
        axis.scatter(wrong, i, s=90, facecolor="white", edgecolor=ENGINE_COLOURS[row["engine"]], linewidth=2, zorder=3)
        axis.scatter(right, i, s=90, color=ENGINE_COLOURS[row["engine"]], zorder=3)
        axis.text(wrong - 0.02, i, f"wrong {wrong:.2f}", ha="right", va="center", fontsize=9)
        axis.text(right + 0.02, i, f"right {right:.2f}", ha="left", va="center", fontsize=9)
    axis.set_yticks(range(len(rows)), [ENGINE_NAMES[r["engine"]] for r in rows])
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.set_xlim(0, 1.15)
    axis.set_xticks(np.arange(0, 1.01, 0.2))
    axis.set_xlabel("Mean confidence reported by the engine")
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    _title(
        axis,
        "Does confidence separate right boxes from wrong ones?",
        "No preprocessing. A wider gap makes confidence more useful for flagging errors.",
    )
    figure.savefig(out / "confidence.png")
    plt.close(figure)


def main(results: Path = Path("results")) -> None:
    summary = json.loads((results / "benchmark_summary.json").read_text(encoding="utf-8"))
    out = results / "charts"
    out.mkdir(parents=True, exist_ok=True)
    cer_bars(summary, out)
    accuracy_latency(summary, out)
    slices = {k: v for k, v in SLICE_NAMES.items() if any(r["slice"] == k for r in summary["per_slice"])}
    heatmap(summary, summary["per_slice"], "slice", slices, "Error rate by document type", out / "cer_by_slice.png")
    kinds = {
        r["degradation"]: "JPEG" if r["degradation"] == "jpeg" else r["degradation"].replace("_", " ").capitalize()
        for r in summary["per_degradation"]
    }
    if kinds:
        heatmap(
            summary,
            summary["per_degradation"],
            "degradation",
            kinds,
            "Error rate by phone-photo condition",
            out / "cer_by_degradation.png",
        )
    confidence(summary, out)
    print(f"Charts written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
