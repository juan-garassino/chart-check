"""The chart table: one row per chart (real or synthetic), its labels, website, splits and standardised image.

Every image is re-encoded the same way (RGB, padded to a white square, 448 px, JPEG 90) so file type, size and
compression can't reveal which website a chart came from. Splits:
  track 1  as on the slides: real dev + val train, the official real test untouched until the final run
  track 2  more real data: all real charts, 20% sealed (from the official test), 80% development pool
Near-duplicates (perceptual hash) always land in the same part and the same fold.
"""
from __future__ import annotations

import json
import logging
import os
from ast import literal_eval
from pathlib import Path
from urllib.parse import urlparse

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SIDE, SEED = 448, 42
ALL_LABELS = ["misrepresentation", "3d", "truncated axis", "inappropriate use of pie chart", "inconsistent tick intervals",
          "dual axis", "inconsistent binning size", "discretized continuous variable", "inappropriate use of line chart",
          "inappropriate item order", "inverted axis", "inappropriate axis range"]
# DROP_LABELS="a,b": train and score only the other issues. "misleading" stays "has any of the 12" (labels are
# dropped, never charts), so recall at 10% false alarms stays comparable with the 12-label runs.
DROP_LABELS = [s.strip() for s in os.getenv("DROP_LABELS", "").split(",") if s.strip()]
if set(DROP_LABELS) - set(ALL_LABELS):
    raise ValueError(f"unknown DROP_LABELS: {sorted(set(DROP_LABELS) - set(ALL_LABELS))}")
LABELS = [lab for lab in ALL_LABELS if lab not in DROP_LABELS]
FOCUS = [lab for lab in ALL_LABELS[:4] if lab in LABELS]  # enough real examples to learn from
log = logging.getLogger(__name__)


def parse(x):
    return literal_eval(x) if isinstance(x, str) else x


def standardise(src: Path, dst: Path) -> tuple[float, int, int]:
    """Pad to a white square, resize to SIDE, save as JPEG. Returns (scale, x offset, y offset) for the boxes."""
    im = Image.open(src)
    if im.mode in ("P", "LA", "RGBA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        im = bg
    im = im.convert("RGB")
    side = max(im.size)
    canvas = Image.new("RGB", (side, side), "white")
    dx, dy = (side - im.width) // 2, (side - im.height) // 2
    canvas.paste(im, (dx, dy))
    canvas.resize((SIDE, SIDE), Image.Resampling.LANCZOS).save(dst, quality=90)
    return SIDE / side, dx, dy


AUX = ["aux_has_axis", "aux_two_y_axes", "aux_y_starts_above_0", "aux_y_inverted", "aux_uneven_ticks"]


def axis_attributes(path: Path | None) -> dict:
    """What the synthetic axis metadata says, as yes/no attributes a model can learn to see (auxiliary targets)."""
    out = dict.fromkeys(AUX, 0)
    if path is None or not path.exists():
        return out
    a = json.loads(path.read_text() or "{}")
    if not a.get("axis"):
        return out
    out["aux_has_axis"] = 1
    ax = pd.DataFrame({"axis": a["axis"], "label": a["label"], "pos": a["relative_position"]})
    out["aux_two_y_axes"] = int((ax.axis == "y2").any())
    for name, g in ax.groupby("axis"):
        vals = pd.to_numeric(g.sort_values("pos").label, errors="coerce").dropna().to_numpy()
        if len(vals) < 3:
            continue
        d = np.diff(vals)
        if name.startswith("y"):
            out["aux_y_starts_above_0"] |= int(vals.min() > 0)
            out["aux_y_inverted"] |= int((d < 0).all())
        if np.abs(d).max() > 0 and (np.abs(d).max() - np.abs(d).min()) / np.abs(d).max() > 0.05:
            out["aux_uneven_ticks"] = 1
    return out


def _standardise_job(job):
    src, dst = job
    return standardise(src, dst)


def groups_by_hash(hashes: list, max_distance: int = 6) -> np.ndarray:
    """Union-find over perceptual hashes: charts within max_distance bits are the same chart (reposts, crops)."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    bits = np.array([h.hash.flatten() for h in hashes])
    for i in range(len(bits)):
        close = np.flatnonzero((bits[i + 1:] != bits[i]).sum(1) <= max_distance) + i + 1
        for j in close:
            parent[find(j)] = find(i)
    return np.array([find(i) for i in range(len(bits))])


def build() -> pd.DataFrame:
    (DATA / "img").mkdir(exist_ok=True)
    real = json.loads((DATA / "misviz.json").read_text(encoding="utf8"))
    synth = json.loads((DATA / "misviz_synth.json").read_text(encoding="utf8"))
    rows = []
    for i, r in enumerate(real):
        src = DATA / "raw" / "real" / f"{i:04d}.png"
        if src.exists():
            rows.append({"key": f"r{i:04d}", "source": "real", "official": r["split"], "src": src, "labels": parse(r["misleader"]),
                         "chart_type": parse(r["chart_type"]), "site": urlparse(r["image_url"]).netloc, "bbox": parse(r["bbox"]), "axis": None})
    for i in json.loads((DATA / "synth_sample.json").read_text()):
        r = synth[i]
        src = DATA / "raw" / "synth" / Path(r["image_path"]).name
        if src.exists():
            ax = DATA / "raw" / "synth" / Path(r["axis_data_path"]).name
            rows.append({"key": f"s{i:05d}", "source": "synth", "official": r["split"], "src": src, "labels": parse(r["misleader"]),
                         "chart_type": parse(r["chart_type"]), "site": "synthetic", "bbox": [], "axis": ax.name if ax.exists() else None})
    df = pd.DataFrame(rows)
    aux = pd.DataFrame([axis_attributes(DATA / "raw" / "synth" / a) if isinstance(a, str) else dict.fromkeys(AUX, np.nan) for a in df.axis], index=df.index)
    df = pd.concat([df, aux], axis=1)
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(r.src, DATA / "img" / f"{r.key}.jpg") for r in df.itertuples()]
    with ProcessPoolExecutor(4) as pool:
        geo = list(pool.map(_standardise_job, jobs, chunksize=64))
    hashes = [imagehash.phash(Image.open(dst)) if src == "real" else None for (_, dst), src in zip(jobs, df.source)]
    df["scale"], df["dx"], df["dy"] = zip(*geo)
    df["img"] = df.key + ".jpg"
    df["misleading"] = df.labels.str.len().gt(0).astype(int)
    for lab in ALL_LABELS:
        df[lab] = df.labels.map(lambda m, lab=lab: int(lab in m))
    real_rows = df.source.eq("real").to_numpy()
    df["group"] = -1
    df.loc[real_rows, "group"] = groups_by_hash([h for h in hashes if h is not None])
    return splits(df.drop(columns=["src"]))


def splits(df: pd.DataFrame) -> pd.DataFrame:
    real = df.source.eq("real")
    strat = df.site.where(df.site.isin(["64.media.tumblr.com", "i.redd.it", "raw.githubusercontent.com", "i.imgur.com"]), "other") \
        + "|" + df.misleading.astype(str) + "|" + df.labels.map(lambda m: m[0] if m else "none")
    # track 1: as on the slides
    df["t1"] = np.where(~real, "synth", np.where(df.official.eq("test"), "test", "train"))
    # track 2: whole near-duplicate groups go to the sealed part; drawn from the official test
    df["t2"] = np.where(~real, "synth", "train")
    test_groups = df.loc[real & df.official.eq("test"), "group"].unique()
    rng = np.random.default_rng(SEED)
    cand = df[real & df.group.isin(test_groups)]
    target = int(0.2 * real.sum())
    gk = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    _, sealed = next(gk.split(cand, strat[cand.index], groups=cand.group))  # about a quarter of the test = 20% of all real
    sealed_groups = set(cand.iloc[sealed].group)
    df.loc[real & df.group.isin(sealed_groups), "t2"] = "test"
    # folds, grouped and stratified, for each track's real training charts
    for t in ("t1", "t2"):
        df[f"{t}_fold"] = -1
        tr = df[df[t].eq("train")]
        for k, (_, idx) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, strat[tr.index], groups=tr.group)):
            df.loc[tr.index[idx], f"{t}_fold"] = k
    log.info("real %d (t2 sealed %d, target %d), synthetic %d, near-duplicate groups merging %d charts", real.sum(),
             df.t2.eq("test").sum(), target, (~real).sum(), real.sum() - df.loc[real, "group"].nunique())
    _ = rng
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = build()
    df.to_parquet(DATA / "charts.parquet")
    print(df.groupby(["source", "t1", "t2"]).size().to_string())


if __name__ == "__main__":
    main()
