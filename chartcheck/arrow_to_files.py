"""The Arrow datasets back into the files the training code reads (charts.parquet + img/<key>.jpg), from the Arrow
files only. Proves the Arrow source carries everything; also how a pod trains from the bucket.

    PYTHONPATH=. uv run --with datasets python -m chartcheck.arrow_to_files data/arrow /tmp/from_arrow [--check]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# the same lists as chartcheck.ml_logic.data, repeated so a GPU pod needs only pandas + datasets
ALL_LABELS = ["misrepresentation", "3d", "truncated axis", "inappropriate use of pie chart", "inconsistent tick intervals",
              "dual axis", "inconsistent binning size", "discretized continuous variable", "inappropriate use of line chart",
              "inappropriate item order", "inverted axis", "inappropriate axis range"]
AUX = ["aux_has_axis", "aux_two_y_axes", "aux_y_starts_above_0", "aux_y_inverted", "aux_uneven_ticks"]

log = logging.getLogger("arrow_to_files")


def rebuild(arrow: Path, out: Path) -> pd.DataFrame:
    from datasets import concatenate_datasets, load_from_disk
    (out / "img").mkdir(parents=True, exist_ok=True)
    real = load_from_disk(str(arrow / "real"))["all"]
    s = load_from_disk(str(arrow / "synth_13855"))
    synth = concatenate_datasets([s["train"], s["val"]])
    rows = []
    for ds, source in ((real, "real"), (synth, "synth")):
        for r in ds.cast_column("image", ds.features["image"].__class__(decode=False)):
            (out / "img" / f"{r['key']}.jpg").write_bytes(r["image"]["bytes"])
            row = {"key": r["key"], "source": source, "official": r["official"], "labels": list(r["misleader"]),
                   "chart_type": list(r["chart_type"]), "site": r.get("site", "synthetic") if source == "real" else "synthetic",
                   "img": f"{r['key']}.jpg", "misleading": int(r["is_misleading"])}
            if source == "real":
                row |= {k: r[k] for k in ("group", "t1", "t2", "t1_fold", "t2_fold")} | dict.fromkeys(AUX, np.nan)
            else:
                row |= {"group": -1, "t1": "synth", "t2": "synth", "t1_fold": -1, "t2_fold": -1} | {a: r[a] for a in AUX}
            rows.append(row)
    df = pd.DataFrame(rows)
    df = pd.concat([df[df.source == "real"].sort_values("key"), df[df.source == "synth"].sort_values("key")], ignore_index=True)
    for lab in ALL_LABELS:
        df[lab] = df.labels.map(lambda m, lab=lab: int(lab in m))
    df.to_parquet(out / "charts.parquet")
    return df


def check(df: pd.DataFrame, out: Path) -> None:
    from chartcheck.ml_logic import data as d
    assert d.ALL_LABELS == ALL_LABELS and d.AUX == AUX
    DATA = d.DATA
    ref = pd.read_parquet(DATA / "charts.parquet")
    assert len(df) == len(ref) and (df.key.to_numpy() == ref.key.to_numpy()).all(), "rows or row order differ"
    cols = ["source", "official", "site", "img", "misleading", "group", "t1", "t2", "t1_fold", "t2_fold", *ALL_LABELS]
    for c in cols:
        assert (df[c].astype(str).to_numpy() == ref[c].astype(str).to_numpy()).all(), f"column {c} differs"
    syn = ref.source.eq("synth")
    for a in AUX:
        assert (df.loc[syn, a].to_numpy() == ref.loc[syn, a].to_numpy()).all(), f"{a} differs on synthetic charts"
    assert all(list(a) == list(b) for a, b in zip(df.labels, ref.labels)), "labels differ"
    diff = [k for k in ref.key if (out / "img" / f"{k}.jpg").read_bytes() != (DATA / "img" / f"{k}.jpg").read_bytes()]
    assert not diff, f"{len(diff)} images differ, e.g. {diff[:3]}"
    log.info("identical: %d rows, %d columns, %d images byte for byte", len(df), len(cols) + len(AUX) + 1, len(ref))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("arrow", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true", help="compare with data/charts.parquet and data/img")
    a = p.parse_args()
    df = rebuild(a.arrow, a.out)
    log.info("%d charts → %s", len(df), a.out)
    if a.check:
        check(df, a.out)


if __name__ == "__main__":
    main()
