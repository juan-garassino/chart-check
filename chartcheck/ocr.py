"""Read the axis: Tesseract OCR on the original chart image → numeric tick labels → axis features.

Per chart (original resolution, data/raw/): numbers found by Tesseract with their boxes. The y-axis = the largest group
of numbers stacked in one column on the left half; the x-axis = the largest group in one row on the bottom half.
Features (12): has y ticks, y ticks start above zero, smallest/largest tick, inverted (values grow downwards),
uneven y steps, value/pixel non-linearity, has x ticks, uneven x steps, number of numbers, % numbers sum to ~100,
how far the % sum is from 100.
Checked first on 400 synthetic charts against their true axis metadata (aux_* columns), then run on all real charts.
Output: data/ocr/axis_features.npy (rows of data/charts.parquet; synthetic rows not read = 0) + data/ocr/check.json.

    uv run python -m chartcheck.ocr
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from chartcheck.ml_logic.data import DATA

log = logging.getLogger("ocr")
os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one thread per Tesseract: 4 processes in parallel instead of 4x4 threads fighting
NAMES = ["has_y_ticks", "y_starts_above_zero", "y_min_over_max", "y_inverted", "y_uneven_steps", "y_nonlinear",
         "has_x_ticks", "x_uneven_steps", "log_numbers", "pct_sums_to_100", "pct_sum_gap", "y_min_log"]
NUM = re.compile(r"^[-−–]?[$€£]?\d{1,3}([,.\s]\d{3})*([.,]\d+)?[%kKmMbB]?$|^[-−–]?\d+([.,]\d+)?%?$")


def parse_number(t: str) -> tuple[float, bool] | None:
    t = t.strip().replace("−", "-").replace("–", "-")
    if not NUM.match(t):
        return None
    pct = t.endswith("%")
    mult = {"k": 1e3, "m": 1e6, "b": 1e9}.get(t[-1].lower(), 1)
    s = re.sub(r"[$€£%kKmMbB\s]", "", t)
    if s.count(",") and s.count("."):
        s = s.replace(",", "")
    elif s.count(",") == 1 and len(s.split(",")[1]) != 3:
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s) * mult, pct
    except ValueError:
        return None


def read(path: str) -> list[dict]:
    """Tesseract words with boxes (sparse text mode: charts are not paragraphs)."""
    r = subprocess.run(["tesseract", path, "-", "--psm", "11", "tsv"], capture_output=True, text=True, timeout=60)
    words = []
    for line in r.stdout.splitlines()[1:]:
        f = line.split("\t")
        if len(f) == 12 and f[11].strip() and float(f[10]) > 30:
            words.append({"x": int(f[6]) + int(f[8]) / 2, "y": int(f[7]) + int(f[9]) / 2, "h": int(f[9]), "text": f[11]})
    return words


def uneven(values: np.ndarray) -> float:
    d = np.diff(np.sort(values))
    d = d[d != 0]
    return float(np.std(d) / (abs(np.mean(d)) + 1e-9)) if len(d) >= 2 else 0.0


def features(path: str) -> tuple[list[float], str]:
    """Axis features + every word Tesseract read (for the text model)."""
    try:
        from PIL import Image
        W, H = Image.open(path).size
        words = read(path)
    except Exception:
        return [0.0] * len(NAMES), ""
    text = " ".join(w["text"] for w in words)
    nums = [(w, *p) for w in words if (p := parse_number(w["text"])) is not None]
    out = dict.fromkeys(NAMES, 0.0)
    out["log_numbers"] = float(np.log1p(len(nums)))
    pcts = [v for w, v, pct in nums if pct]
    if len(pcts) >= 2:
        s = sum(pcts)
        out["pct_sum_gap"] = float(min(abs(s - 100), 200) / 100)
        out["pct_sums_to_100"] = float(abs(s - 100) <= 2)
    left = [(w, v) for w, v, _ in nums if w["x"] < 0.5 * W]
    best = []
    for w, _ in left:  # numbers in one column with w (x centres within 4% of the width)
        col = [(u, v) for u, v in left if abs(u["x"] - w["x"]) < 0.04 * W]
        if len(col) > len(best):
            best = col
    if len(best) >= 3:
        ys = np.array([u["y"] for u, _ in best]); vs = np.array([v for _, v in best])
        out["has_y_ticks"] = 1.0
        lo, hi = vs.min(), vs.max()
        out["y_starts_above_zero"] = float(lo > 0)
        out["y_min_over_max"] = float(lo / hi) if hi > 0 and lo >= 0 else 0.0
        out["y_min_log"] = float(np.sign(lo) * np.log1p(abs(lo)))
        slope = np.polyfit(ys, vs, 1)[0]
        out["y_inverted"] = float(slope > 0)  # image y grows downwards: values growing with y = inverted axis
        out["y_uneven_steps"] = min(uneven(vs), 5.0)
        res = vs - np.polyval(np.polyfit(ys, vs, 1), ys)
        out["y_nonlinear"] = float(min(np.std(res) / (np.std(vs) + 1e-9), 1.0))
    bottom = [(w, v) for w, v, _ in nums if w["y"] > 0.5 * H]
    best = []
    for w, _ in bottom:
        row = [(u, v) for u, v in bottom if abs(u["y"] - w["y"]) < 0.03 * H]
        if len(row) > len(best):
            best = row
    if len(best) >= 3:
        xs = np.array([u["x"] for u, _ in best]); vs = np.array([v for _, v in best])
        out["has_x_ticks"] = 1.0
        o = np.argsort(xs)
        # uneven: value steps vs pixel steps disagree (e.g. years 1990, 2000, 2010, 2012 equally spaced)
        dv, dx = np.diff(vs[o]), np.diff(xs[o])
        ok = dx > 0
        if ok.sum() >= 2:
            r = dv[ok] / dx[ok]
            out["x_uneven_steps"] = float(min(np.std(r) / (abs(np.mean(r)) + 1e-9), 5.0))
    return [out[n] for n in NAMES], text


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = pd.read_parquet(DATA / "charts.parquet").reset_index(drop=True)
    (DATA / "ocr").mkdir(exist_ok=True)
    # 1) check on synthetic charts, where the true axis facts are known
    syn = df[df.source.eq("synth") & df.aux_has_axis.eq(1)].sample(400, random_state=0)
    spaths = [str(DATA / "raw" / "synth" / a.replace(".json", ".png")) for a in syn.axis]
    with ProcessPoolExecutor(4) as pool:
        S = np.array([f for f, _ in pool.map(features, spaths, chunksize=8)])
    check = {"charts": len(syn), "y_ticks_found": float(S[:, 0].mean())}
    for truth, col in (("aux_y_starts_above_0", "y_starts_above_zero"), ("aux_y_starts_above_0", "y_min_over_max"),
                       ("aux_y_inverted", "y_inverted"), ("aux_uneven_ticks", "y_uneven_steps"), ("aux_uneven_ticks", "x_uneven_steps")):
        y = syn[truth].to_numpy()
        if 0 < y.mean() < 1:
            check[f"{col} vs {truth} (ROC)"] = float(roc_auc_score(y, S[:, NAMES.index(col)]))
    log.info("synthetic check: %s", check)
    (DATA / "ocr" / "check.json").write_text(json.dumps(check, indent=1))
    # 2) every real chart
    real = df[df.source.eq("real")]
    paths = [str(DATA / "raw" / "real" / f"{k[1:]}.png") for k in real.key]
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(features, paths, chunksize=8))
    F = np.array([f for f, _ in got])
    pd.DataFrame({"key": real.key.to_numpy(), "text": [t for _, t in got]}).to_parquet(DATA / "ocr" / "words.parquet")
    A = np.zeros((len(df), len(NAMES)), np.float32)
    A[real.index] = F
    np.save(DATA / "ocr" / "axis_features.npy", A)
    log.info("real charts: y ticks found on %.0f%%, x ticks on %.0f%%", 100 * F[:, 0].mean(), 100 * F[:, 6].mean())


if __name__ == "__main__":
    main()
