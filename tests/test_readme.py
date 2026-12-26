"""The README may only quote numbers that the benchmark produced."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "benchmark_summary.json"
PIPELINES = {"None": "none", "Basic": "basic", "Full": "full", "Full, no threshold": "full_no_threshold"}


def table_rows(text: str) -> list[list[str]]:
    lines = [line for line in text.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


@pytest.mark.skipif(not SUMMARY.exists(), reason="no benchmark results yet")
def test_readme_results_match_the_summary():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = re.search(r"<!-- results:start.*?-->(.*?)<!-- results:end -->", readme, re.S).group(1)
    overall = {(r["engine"], r["preprocessing"]): r for r in json.loads(SUMMARY.read_text())["overall"]}
    rows = table_rows(block)
    assert rows
    for engine, pipeline, cer, interval, wer, fields, latency, pages in rows:
        expected = overall[engine.lower(), PIPELINES[pipeline]]
        assert float(cer) == expected["cer"]
        assert [float(x) for x in interval.split(" to ")] == [expected["cer_low"], expected["cer_high"]]
        assert float(wer) == expected["wer"]
        assert float(fields) == pytest.approx(expected["field_accuracy"], abs=0.051)
        assert int(latency) == expected["latency_median_ms"]
        assert int(pages) == expected["n"]


@pytest.mark.skipif(not SUMMARY.exists(), reason="no benchmark results yet")
def test_research_note_overall_table_matches_the_summary():
    note = (ROOT / "docs" / "research-note.md").read_text(encoding="utf-8")
    block = note.split("### Overall")[1].split("###")[0]
    overall = {(r["engine"], r["preprocessing"]): r for r in json.loads(SUMMARY.read_text())["overall"]}
    rows = table_rows(block)
    assert len(rows) == len(overall)
    for engine, pipeline, cer, wer, fields, latency in rows:
        expected = overall[engine.lower(), PIPELINES[pipeline]]
        numbers = [float(x) for x in re.findall(r"[\d.]+", cer)]
        assert numbers == [expected["cer"], expected["cer_low"], expected["cer_high"]]
        assert float(wer) == expected["wer"]
        assert float(fields) == pytest.approx(expected["field_accuracy"], abs=0.051)
        assert int(latency) == expected["latency_median_ms"]
