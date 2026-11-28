"""Chart Check API: upload a chart image, get the chance it is misleading, the likely issues and a heatmap.

A design check, not a fact check: it says nothing about whether the numbers are true.
"""
from __future__ import annotations

import base64
import json
import logging
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from chartcheck.ml_logic.data import FOCUS, ROOT
from chartcheck.ml_logic.explain import EXPLAIN, gradcam, overlay, prepare
from chartcheck.ml_logic.metrics import TARGETS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
app = FastAPI(title="Chart Check")
MAX_BYTES = 15_000_000


class Issue(BaseModel):
    label: str
    probability: float
    flagged: bool
    explanation: str


class Verdict(BaseModel):
    misleading_probability: float
    misleading: bool
    issues: list[Issue]
    heatmap_png_base64: str
    note: str = "A design check, not a fact check."


@lru_cache
def model_and_thresholds():
    import keras
    cfg = json.loads((ROOT / "models" / "serving.json").read_text())
    return keras.models.load_model(ROOT / "models" / cfg["model"], compile=False), cfg["thresholds"]


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/check", response_model=Verdict)
async def check(file: UploadFile = File(...)) -> Verdict:
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="image_too_large")
    try:
        x = prepare(raw)
    except Exception as e:  # not an image
        raise HTTPException(status_code=400, detail=f"not_an_image: {e}")
    model, th = model_and_thresholds()
    p = model.predict(x[None], verbose=0)[0]
    issues = [Issue(label=t, probability=float(p[j]), flagged=bool(p[j] >= th[t]), explanation=EXPLAIN[t])
              for j, t in enumerate(TARGETS) if t != "misleading" and t in FOCUS]
    issues.sort(key=lambda i: -i.probability)
    target = TARGETS.index(issues[0].label) if issues and issues[0].flagged else 0
    cam = gradcam(model, x, target)
    return Verdict(misleading_probability=float(p[0]), misleading=bool(p[0] >= th["misleading"]), issues=issues,
                   heatmap_png_base64=base64.b64encode(overlay(x, cam)).decode())
