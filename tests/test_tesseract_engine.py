import os
import shutil

import pytest

from indicdoc.engines.base import EngineUnavailable, warm_up_image
from indicdoc.engines.tesseract_engine import TesseractEngine, thread_limit


def test_thread_limit_is_restored(monkeypatch):
    monkeypatch.setenv("OMP_THREAD_LIMIT", "3")
    with thread_limit(1):
        assert os.environ["OMP_THREAD_LIMIT"] == "1"
    assert os.environ["OMP_THREAD_LIMIT"] == "3"
    monkeypatch.delenv("OMP_THREAD_LIMIT")
    with pytest.raises(ValueError), thread_limit(1):
        raise ValueError
    assert "OMP_THREAD_LIMIT" not in os.environ


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")
def test_slow_page_is_stopped_with_a_clear_message():
    with pytest.raises(EngineUnavailable, match="took too long"):
        TesseractEngine(timeout_seconds=0.001).run(warm_up_image(), ["en"])
