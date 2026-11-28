"""API smoke tests (FastAPI TestClient). Skipped until models/serving.json exists (after the fine-tuning run)."""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from chartcheck.ml_logic.data import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "serving.json").exists(), reason="no serving model yet")


@pytest.fixture(scope="module")
def client():
    from chartcheck.api.fast import app
    return TestClient(app)


def bar_chart() -> bytes:
    im = Image.new("RGB", (400, 300), "white")
    d = ImageDraw.Draw(im)
    d.line((40, 260, 380, 260), fill="black")
    d.line((40, 20, 40, 260), fill="black")
    for i, h in enumerate((120, 180, 90, 210)):
        d.rectangle((70 + i * 75, 260 - h, 115 + i * 75, 260), fill="steelblue")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json() == {"ok": True}


def test_check_a_chart(client):
    r = client.post("/check", files={"file": ("chart.png", bar_chart(), "image/png")})
    assert r.status_code == 200
    v = r.json()
    assert 0 <= v["misleading_probability"] <= 1 and len(v["issues"]) == 4 and v["heatmap_png_base64"]


def test_not_an_image(client):
    assert client.post("/check", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
