"""End-to-end smoke test: a tiny dataset through the whole benchmark with a fake engine."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FakeEngine

from indicdoc import benchmark

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mini(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("mini")
    command = [
        sys.executable,
        str(ROOT / "data/generate_dataset.py"),
        "--out",
        str(folder),
        "--seed",
        "3",
        "--per-slice",
        "1",
    ]
    subprocess.run(command, check=True, capture_output=True)
    return folder


def test_dataset_is_reproducible(mini, tmp_path):
    command = [
        sys.executable,
        str(ROOT / "data/generate_dataset.py"),
        "--out",
        str(tmp_path),
        "--seed",
        "3",
        "--per-slice",
        "1",
    ]
    subprocess.run(command, check=True, capture_output=True)
    assert (tmp_path / "metadata.json").read_bytes() == (mini / "metadata.json").read_bytes()


def test_benchmark_end_to_end(mini, tmp_path, monkeypatch, capsys):
    engine = FakeEngine()
    engine.name = "tesseract"
    monkeypatch.setitem(benchmark.ENGINES, "tesseract", lambda: engine)
    monkeypatch.setitem(benchmark.ENGINES, "paddleocr", lambda: FakeEngine(available=False))
    dataset = benchmark.load_dataset(mini)

    assert benchmark.recognise(dataset, mini, "tesseract", ["none", "full"], tmp_path) is None
    reason = benchmark.recognise(dataset, mini, "paddleocr", ["none"], tmp_path)
    assert reason == "not installed"
    summary = benchmark.score_all(dataset, tmp_path, {"paddleocr": reason})

    pages = len(dataset["documents"])
    assert [entry["n"] for entry in summary["overall"]] == [pages, pages]
    assert summary["engines"]["paddleocr"] == {"available": False, "reason": "not installed"}
    assert summary["field_rule_ceiling"]["accuracy"] == 100
    assert all(
        "n" in entry for key in ("overall", "per_slice", "fields", "preprocessing_effect") for entry in summary[key]
    )
    assert json.loads((tmp_path / "benchmark_summary.json").read_text(encoding="utf-8")) == summary

    runs = len(engine.seen_shapes)
    benchmark.recognise(dataset, mini, "tesseract", ["none", "full"], tmp_path)
    assert len(engine.seen_shapes) == runs, "finished pages must not be read again"
