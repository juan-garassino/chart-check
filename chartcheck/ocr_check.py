"""How well does OCR read a chart's axes? Measured on synthetic charts, where every tick label is known.

The earlier check (ocr.py) mixed two things: reading the text, and our rules for finding the axes. It also used
"y starts above zero" as the truth, which is true for any axis of years (1990 … 2016). This check separates them:

  tick recall      share of the true tick labels found in the OCR text (numbers compared by value: 2,500,000 = 2.5M)
  axis read        share of numeric value axes (not years) with at least 3 of their tick values read
  truncated rule   value axis = the numbers in one column (left) or one row (bottom), years left out;
                   "truncated" = its smallest number > 0. Compared with the truth from the metadata.

Engines: tesseract (as in ocr.py) and rapidocr (PaddleOCR's detection + recognition models through ONNX, CPU).

    uv run --with rapidocr --with onnxruntime python -m chartcheck.ocr_check [--n 300]   → data/ocr/check_v2.json
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from chartcheck.ml_logic.data import DATA
from chartcheck.ocr import parse_number, read_tesseract as tesseract_words

log = logging.getLogger("ocr_check")


def is_year(v: float) -> bool:
    return float(v).is_integer() and 1800 <= v <= 2100


def truth(meta: dict) -> dict | None:
    """The value axis (numeric, not years) from the metadata: its tick values and whether it starts above zero."""
    if not meta.get("axis"):
        return None
    ax = pd.DataFrame({"axis": meta["axis"], "label": meta["label"], "pos": meta["relative_position"]})
    labels = [str(x) for x in ax.label]
    best = None
    for name, g in ax.groupby("axis"):
        vals = pd.to_numeric(g.label, errors="coerce")
        if vals.notna().all() and len(vals) >= 3 and not all(is_year(v) for v in vals):
            best = best or (name, vals.to_numpy(float))
    if best is None:
        return {"labels": labels, "values": None}
    return {"labels": labels, "values": best[1], "truncated": int(best[1].min() > 0)}


def rapid_words(engine, path: str) -> list[dict]:
    res = engine(path)
    txts, boxes = getattr(res, "txts", None), getattr(res, "boxes", None)
    if txts is None:  # older rapidocr_onnxruntime: (list of [box, text, score], elapsed)
        items = res[0] or []
        boxes, txts = [b for b, _, _ in items], [t for _, t, _ in items]
    words = []
    for t, b in zip(txts or [], boxes if boxes is not None else []):
        b = np.asarray(b, float)
        words.append({"x": float(b[:, 0].mean()), "y": float(b[:, 1].mean()), "h": float(np.ptp(b[:, 1])), "text": str(t)})
    return words


def tokens(words: list[dict]) -> list[dict]:
    """Split multi-word boxes (a line detector may read '0 500 1000' as one box) into tokens at estimated positions."""
    out = []
    for w in words:
        parts = w["text"].split()
        for i, p in enumerate(parts):
            out.append({**w, "text": p, "x": w["x"] + (i - (len(parts) - 1) / 2) * w["h"] * 2})
    return out


def score(words: list[dict], t: dict, W: int, H: int) -> dict:
    toks = tokens(words)
    texts = {w["text"].lower().strip(".,:;") for w in toks}
    nums = [(w, p[0]) for w in toks if (p := parse_number(w["text"])) is not None]
    values = [v for _, v in nums]
    found = 0
    for lab in t["labels"]:
        v = pd.to_numeric(lab, errors="coerce")
        if pd.notna(v):
            found += any(np.isclose(v, u, rtol=1e-3) for u in values)
        else:
            found += lab.lower().strip() in texts
    out = {"tick_recall": found / max(1, len(t["labels"]))}
    if t["values"] is not None:
        out["axis_read"] = int(sum(any(np.isclose(v, u, rtol=1e-3) for u in values) for v in t["values"]) >= 3)
        group = []
        for side, key, tol, keep in (("left", "x", 0.04 * W, lambda w: w["x"] < 0.5 * W), ("bottom", "y", 0.03 * H, lambda w: w["y"] > 0.5 * H)):
            cand = [(w, v) for w, v in nums if keep(w) and not is_year(v)]
            for w, _ in cand:
                g = [(u, v) for u, v in cand if abs(u[key] - w[key]) < tol]
                if len(g) > len(group):
                    group = g
        if len(group) >= 3:
            vs = np.array([v for _, v in group])
            out["truncated_pred"] = float(vs.min() > 0)
            out["min_over_max"] = float(vs.min() / vs.max()) if vs.max() > 0 else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from PIL import Image
    from rapidocr import RapidOCR
    engine = RapidOCR()
    df = pd.read_parquet(DATA / "charts.parquet")
    syn = df[df.source.eq("synth") & df.aux_has_axis.eq(1)].sample(a.n, random_state=0)
    rows = []
    for k, r in enumerate(syn.itertuples()):
        meta = json.loads((DATA / "raw" / "synth" / r.axis).read_text() or "{}")
        t = truth(meta)
        if t is None:
            continue
        stem = DATA / "raw" / "synth" / r.axis.removesuffix(".json")
        found = [stem.with_name(stem.name + ext) for ext in (".png", ".jpg", ".jpeg") if stem.with_name(stem.name + ext).exists()]
        if not found:  # a few synthetic charts ship metadata without an image
            continue
        path = str(found[0])
        W, H = Image.open(path).size
        row = {"key": r.key, "has_value_axis": t["values"] is not None, "truncated": t.get("truncated")}
        for name, reader in (("tesseract", tesseract_words), ("rapidocr", lambda p: rapid_words(engine, p))):
            t0 = time.perf_counter()
            words = reader(path)
            row[f"{name}_seconds"] = time.perf_counter() - t0
            row.update({f"{name}_{m}": v for m, v in score(words, t, W, H).items()})
        rows.append(row)
        if k % 50 == 0:
            log.info("%d / %d", k, a.n)
    R = pd.DataFrame(rows)
    rep = {"charts": len(R), "with_value_axis": int(R.has_value_axis.sum()), "engines": {}}
    v = R[R.has_value_axis]
    for name in ("tesseract", "rapidocr"):
        e = {"tick_recall": float(R[f"{name}_tick_recall"].mean()), "seconds_per_chart": float(R[f"{name}_seconds"].mean()),
             "value_axis_read": float(v[f"{name}_axis_read"].mean())}
        got = v[v[f"{name}_truncated_pred"].notna()] if f"{name}_truncated_pred" in v else v.iloc[:0]
        e["value_axis_found_by_rules"] = float(len(got) / max(1, len(v)))
        if len(got) and 0 < got.truncated.mean() < 1:
            e["truncated_rule_accuracy"] = float((got[f"{name}_truncated_pred"] == got.truncated).mean())
            e["truncated_min_over_max_roc"] = float(roc_auc_score(got.truncated, got[f"{name}_min_over_max"]))
            e["truncated_charts_scored"] = int(len(got))
        rep["engines"][name] = e
    log.info("%s", json.dumps(rep, indent=1))
    (DATA / "ocr").mkdir(exist_ok=True)
    (DATA / "ocr" / "check_v2.json").write_text(json.dumps(rep, indent=1))
    R.to_parquet(DATA / "ocr" / "check_v2_rows.parquet")


if __name__ == "__main__":
    main()
