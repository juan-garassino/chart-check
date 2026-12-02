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
import time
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
MAX_BOXES = 64  # the box set: every OCR box as one row, padded with empty rows or cut to MAX_BOXES
BOX_COLS = ["x", "y", "height", "is_number", "sign", "log_abs_value", "present"]  # x, y, height ÷ image size; present = mask


def reading_order(words: list[dict], H: int) -> list[dict]:
    return sorted(words, key=lambda w: (round(w["y"] / max(H, 1), 2), w["x"]))[:MAX_BOXES]


def box_rows(words: list[dict], W: int, H: int) -> np.ndarray:
    """(MAX_BOXES, 7): one row per OCR box in reading order (top to bottom, left to right), zeros = padding."""
    M = np.zeros((MAX_BOXES, len(BOX_COLS)), np.float32)
    for i, w in enumerate(reading_order(words, H)):
        p = parse_number(w["text"])
        M[i] = [w["x"] / W, w["y"] / H, w["h"] / H, float(p is not None), float(np.sign(p[0])) if p else 0.0,
                float(np.log1p(abs(p[0]))) / 10 if p else 0.0, 1.0]
    return M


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


ENGINE = os.getenv("OCR_ENGINE", "rapidocr")  # rapidocr: 76% of tick labels read on synthetic charts, tesseract 35% (ocr_check.py)
# One ONNX thread per process by default: RapidOCR's default (-1 = every core in every process) made 4 processes on a
# 4-core laptop choke each other (load 33, one chart per ~minute). OCR_PROCS processes x OCR_THREADS threads.
OCR_THREADS = int(os.getenv("OCR_THREADS", "1"))
OCR_CUDA = os.getenv("OCR_CUDA") == "1"  # onnxruntime-gpu on a GPU pod
_RAPID = None


def n_procs() -> int:
    """OCR_PROCS, else the CPUs this process may use (a container's cgroup quota, not the host's core count)."""
    if os.getenv("OCR_PROCS"):
        return int(os.environ["OCR_PROCS"])
    if os.getenv("RUNPOD_CPU_COUNT"):  # RunPod's own vCPU count: some hosts show all 256 cores and no cgroup limit
        return max(1, min(16, int(os.environ["RUNPOD_CPU_COUNT"])))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, min(16, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, min(16, len(os.sched_getaffinity(0))))  # never more than 16: one RapidOCR process takes ~0.4 GB


def read(path: str) -> list[dict]:
    """Words with boxes: RapidOCR (PaddleOCR models through ONNX) by default, or Tesseract (OCR_ENGINE=tesseract)."""
    if ENGINE == "rapidocr":
        global _RAPID
        if _RAPID is None:
            from rapidocr import RapidOCR
            _RAPID = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": OCR_THREADS,
                                      "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                                      "EngineConfig.onnxruntime.use_cuda": OCR_CUDA, "Global.log_level": "warning"})
        from chartcheck.ocr_check import rapid_words, tokens
        return tokens(rapid_words(_RAPID, path))
    return read_tesseract(path)


def read_tesseract(path: str) -> list[dict]:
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


def features(path: str) -> tuple[list[float], str, np.ndarray, list[str]]:
    """Axis features + every word read (for the text model) + the box set (box_rows)."""
    try:
        from PIL import Image
        W, H = Image.open(path).size
        words = read(path)
    except Exception:
        return [0.0] * len(NAMES), "", np.zeros((MAX_BOXES, len(BOX_COLS)), np.float32), []
    text = " ".join(w["text"] for w in words)
    nums = [(w, *p) for w in words if (p := parse_number(w["text"])) is not None]
    out = dict.fromkeys(NAMES, 0.0)
    out["log_numbers"] = float(np.log1p(len(nums)))
    pcts = [v for w, v, pct in nums if pct]
    if len(pcts) >= 2:
        s = sum(pcts)
        out["pct_sum_gap"] = float(min(abs(s - 100), 200) / 100)
        out["pct_sums_to_100"] = float(abs(s - 100) <= 2)
    left = [(w, v) for w, v, _ in nums if w["x"] < 0.5 * W and not (float(v).is_integer() and 1800 <= v <= 2100)]  # years are categories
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
    bottom = [(w, v) for w, v, _ in nums if w["y"] > 0.5 * H]  # years stay: uneven time steps are what this row checks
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
    return [out[n] for n in NAMES], text, box_rows(words, W, H), [w["text"] for w in reading_order(words, H)]


# Synthetic charts read: all of them (2026-12-01: every model pretrains on the same synthetic set). The first pass read
# a fixed sample of 6,000; OCR_PART=rest reads only the others, so the first pass is never redone.
N_SYNTH = int(os.getenv("OCR_SYNTH", "1000000"))
FIRST_PASS = 6000
PART = os.getenv("OCR_PART", "all")


def chart_list(df: pd.DataFrame, n_synth: int | None = None) -> pd.DataFrame:
    """The charts to read: every real chart + synthetic ones (first FIRST_PASS in a fixed random order, then the rest)."""
    syn = df[df.source.eq("synth")].sample(frac=1, random_state=0)
    first = df[df.source.eq("synth")].sample(min(FIRST_PASS, len(syn)), random_state=0)  # the first pass, exactly as it ran
    rest = syn[~syn.index.isin(first.index)]
    n = min(N_SYNTH if n_synth is None else n_synth, len(syn))
    out = pd.concat([df[df.source.eq("real")], first, rest]).iloc[:df.source.eq("real").sum() + n]
    return out.iloc[df.source.eq("real").sum() + len(first):] if PART == "rest" else out


def image_path(r) -> Path:
    """The original image (full resolution): real charts by key, synthetic ones next to their axis file."""
    if r.source == "real":
        return DATA / "raw" / "real" / f"{r.key[1:]}.png"
    raw = DATA / "raw" / "synth" / str(r.axis).replace(".json", ".png") if isinstance(r.axis, str) else None
    return raw if raw is not None and raw.exists() else DATA / "img" / r.img  # a few synthetic charts ship without a raw image


def run_shard(shard: int, n: int, out: Path) -> None:
    """Read shard `shard` of `n` of chart_list(); one .npz per shard (a GPU pod job, or the laptop with n = 1)."""
    df = pd.read_parquet(DATA / "charts.parquet").reset_index(drop=True)
    todo = chart_list(df).iloc[shard::n]
    log.info("shard %d/%d: %d charts, %d processes x %d threads", shard, n, len(todo), n_procs(), OCR_THREADS)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(n_procs()) as pool:
        got = list(pool.map(features, [str(image_path(r)) for r in todo.itertuples()], chunksize=4))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"ocr_{'rest_' if PART == 'rest' else ''}shard_{shard}.npz", row=todo.index.to_numpy(), feats=np.array([g[0] for g in got], np.float32),
                        boxes=np.stack([g[2] for g in got]), text=np.array([g[1] for g in got]),
                        box_text=np.array([json.dumps(g[3]) for g in got]))
    log.info("shard %d done: %.0f s, %.1f s per chart", shard, time.perf_counter() - t0, (time.perf_counter() - t0) / max(1, len(todo)))


def merge(folder: Path) -> None:
    """Shards → data/ocr/{axis_features.npy, boxes.npy, words.parquet, check.json} in the rows of charts.parquet."""
    df = pd.read_parquet(DATA / "charts.parquet").reset_index(drop=True)
    A = np.zeros((len(df), len(NAMES)), np.float32)
    Bx = np.zeros((len(df), MAX_BOXES, len(BOX_COLS)), np.float32)  # charts not read = all padding
    words = []
    for f in sorted(folder.glob("ocr_*shard_*.npz")):
        z = np.load(f)
        A[z["row"]], Bx[z["row"]] = z["feats"], z["boxes"]
        words += [{"key": df.key[r], "text": str(t), "box_text": json.loads(str(b))} for r, t, b in zip(z["row"], z["text"], z["box_text"])]
    W = pd.DataFrame(words)
    expected = chart_list(df)
    assert set(W.key) == set(expected.key), f"{len(set(expected.key) - set(W.key))} charts missing: run every shard"
    (DATA / "ocr").mkdir(exist_ok=True)
    np.save(DATA / "ocr" / "axis_features.npy", A)
    np.save(DATA / "ocr" / "boxes.npy", Bx)
    W.to_parquet(DATA / "ocr" / "words.parquet")  # box_text: the texts of row i of boxes.npy, in the same order
    np.save(DATA / "ocr" / "read.npy", df.key.isin(W.key).to_numpy())  # which rows the OCR has read (pretraining uses only those)
    real = df.source.eq("real").to_numpy()
    syn = df.key.isin(W.key).to_numpy() & ~real & df.aux_has_axis.eq(1).to_numpy()
    check = {"real_charts": int(real.sum()), "synthetic_charts_read": int((df.key.isin(W.key) & ~df.source.eq("real")).sum()),
             "real_y_axis_found": float(A[real, 0].mean()), "real_x_axis_found": float(A[real, 6].mean()),
             "real_boxes_median": float(np.median(Bx[real, :, -1].sum(1))), "synthetic_with_axis": int(syn.sum()),
             "synthetic_y_axis_found": float(A[syn, 0].mean())}
    for truth, col in (("aux_y_starts_above_0", "y_starts_above_zero"), ("aux_y_starts_above_0", "y_min_over_max"),
                       ("aux_y_inverted", "y_inverted"), ("aux_uneven_ticks", "y_uneven_steps"), ("aux_uneven_ticks", "x_uneven_steps")):
        y = df[truth].to_numpy()[syn]
        if 0 < y.mean() < 1:
            check[f"{col} vs {truth} (ROC, synthetic)"] = float(roc_auc_score(y, A[syn, NAMES.index(col)]))
    (DATA / "ocr" / "check.json").write_text(json.dumps(check, indent=1))
    log.info("merged %d charts: %s", len(W), json.dumps(check))


def main() -> None:
    """SHARD=k NSHARDS=n → one shard into OCR_OUT (default /out); --merge DIR → data/ocr/; no arguments → all on this machine."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--merge":
        merge(Path(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--tar-list":  # the raw images a pod needs, relative to the project folder
        df = pd.read_parquet(DATA / "charts.parquet").reset_index(drop=True)
        print("\n".join(str(image_path(r).relative_to(DATA.parent)) for r in chart_list(df).itertuples()))
    elif os.getenv("SHARD"):
        run_shard(int(os.environ["SHARD"]), int(os.environ["NSHARDS"]), Path(os.getenv("OCR_OUT", "/out")))
    else:
        run_shard(0, 1, DATA / "ocr" / "shards")
        merge(DATA / "ocr" / "shards")


if __name__ == "__main__":
    main()
