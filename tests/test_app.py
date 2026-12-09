"""Unit and validation tests for VisionGuard Flask app (23L0923)."""

import io

import pytest
from PIL import Image

from app import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'test.db'}",
        "MAX_UPLOAD_BYTES": 1024 * 50,  # 50 KB for fast 413 test
    })
    with app.test_client() as client:
        yield client


def _make_png_bytes(size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 180, 220)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["roll_number"] == "23L0923"


def test_predict_valid_and_history(client):
    img_bytes = _make_png_bytes()
    resp = client.post("/predict", data={"file": (io.BytesIO(img_bytes), "sample.png", "image/png")})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["label"] in {"Real", "AI-Generated"}
    assert 0.0 <= data["confidence"] <= 1.0

    hist = client.get("/history")
    assert hist.status_code == 200
    assert len(hist.get_json()) == 1


def test_predict_413_oversized(client):
    big_bytes = b"0" * (1024 * 60)
    resp = client.post("/predict", data={"file": (io.BytesIO(big_bytes), "big.png", "image/png")})
    assert resp.status_code == 413


def test_predict_415_unsupported_type(client):
    resp = client.post("/predict", data={"file": (io.BytesIO(b"hello"), "notes.txt", "text/plain")})
    assert resp.status_code == 415


def test_predict_422_corrupt_image(client):
    resp = client.post("/predict", data={"file": (io.BytesIO(b"not-an-image"), "bad.png", "image/png")})
    assert resp.status_code == 422


def test_predict_401_api_key(tmp_path):
    app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'auth.db'}",
        "API_KEY": "secret-23L0923",
    })
    with app.test_client() as auth_client:
        img_bytes = _make_png_bytes()
        resp_missing = auth_client.post("/predict", data={"file": (io.BytesIO(img_bytes), "s.png", "image/png")})
        assert resp_missing.status_code == 401

        resp_bad = auth_client.post(
            "/predict",
            headers={"X-API-Key": "wrong"},
            data={"file": (io.BytesIO(img_bytes), "s.png", "image/png")},
        )
        assert resp_bad.status_code == 401

        resp_ok = auth_client.post(
            "/predict",
            headers={"X-API-Key": "secret-23L0923"},
            data={"file": (io.BytesIO(img_bytes), "s.png", "image/png")},
        )
        assert resp_ok.status_code == 200
