import cv2
import numpy as np
import pytest
from conftest import FakeEngine
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(fake_engine):
    return TestClient(create_app({"fake": fake_engine, "missing": FakeEngine(available=False)}))


def png(width: int = 400, height: int = 200) -> bytes:
    return cv2.imencode(".png", np.full((height, width, 3), 255, np.uint8))[1].tobytes()


def post(client, data: bytes | None = None, name: str = "page.png", **form):
    files = {"image": (name, png() if data is None else data)}
    return client.post("/ocr", files=files, data={"engine": "fake", **form})


def test_health_reports_missing_engines(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["engines"]["fake"]["available"] is True
    assert body["engines"]["missing"] == {"available": False, "reason": "not installed", "version": None}


def test_ocr_returns_ordered_text_boxes_and_fields(client):
    response = post(client)
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Bill No: 7\nTOTAL 1958.00"
    assert body["document_type"] == "receipt"
    assert body["fields"]["total"]["value"] == "1958.00"
    assert body["mean_confidence"] == pytest.approx(0.883, abs=0.001)
    assert body["image"] == {"width": 400, "height": 200, "note": None}
    assert len(body["boxes"]) == 3 and body["latency_ms"] >= 12


def test_boxes_are_in_original_coordinates(client):
    plain = post(client, preprocessing="none").json()["boxes"][0]["polygon"]
    upscaled = post(client, preprocessing="basic").json()["boxes"][0]["polygon"]
    assert np.allclose(np.array(upscaled) * 2, plain)


def test_models_warm_up_once_per_language_set(client, fake_engine):
    post(client)
    post(client)
    post(client, languages="en,hi")
    assert fake_engine.warm_ups == 2


def test_large_image_is_reduced_with_a_note(client, fake_engine):
    body = post(client, png(4000, 1000)).json()
    assert (body["image"]["width"], body["image"]["height"]) == (3000, 750)
    assert "4000 x 1000" in body["image"]["note"]
    assert max(fake_engine.seen_shapes[-1][:2]) == 3000


@pytest.mark.parametrize(
    ("form", "status", "message"),
    [
        ({"engine": "nope"}, 422, "Unknown engine"),
        ({"engine": "missing"}, 503, "not installed"),
        ({"preprocessing": "nope"}, 422, "Unknown preprocessing"),
        ({"languages": "fr"}, 422, "Languages"),
        ({"languages": "en,hi,kn"}, 422, "one script"),
        ({"document_type": "nope"}, 422, "document type"),
    ],
)
def test_bad_options(client, form, status, message):
    response = post(client, **form)
    assert response.status_code == status
    assert message in response.json()["detail"]


def test_bad_files(client):
    assert post(client, b"not an image").status_code == 415
    gif = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
    assert post(client, gif, "x.gif").status_code == 415
    assert post(client, b"0" * (10 * 1024 * 1024 + 1)).status_code == 413
    assert client.post("/ocr", data={"engine": "fake"}).status_code == 422


def test_cross_origin_access_is_opt_in(fake_engine, monkeypatch):
    origin = {"Origin": "https://demo.example"}
    closed = TestClient(create_app({"fake": fake_engine})).get("/health", headers=origin)
    assert "access-control-allow-origin" not in closed.headers
    monkeypatch.setenv("INDICDOC_ALLOWED_ORIGINS", "https://demo.example")
    opened = TestClient(create_app({"fake": fake_engine})).get("/health", headers=origin)
    assert opened.headers["access-control-allow-origin"] == "https://demo.example"
