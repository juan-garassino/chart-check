"""The shareable part of the data: labels, splits, groups, curve membership. No images (not ours to share).

    PYTHONPATH=. uv run python -m chartcheck.export_public   → data/public/
    gcloud storage cp -r data/public/* gs://garassino-ml-public/chart-check/
"""
from __future__ import annotations

import logging
import shutil

import pandas as pd

from chartcheck.gpu.finetune import curve_split
from chartcheck.ml_logic.data import DATA, ROOT

log = logging.getLogger("export_public")
OUT = DATA / "public"


def splits(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["misviz_index"] = df.key.str[1:].astype(int)
    df["in_synth_training"] = df.source.eq("synth") & df.official.isin(["train", "train_small"])
    for n in (500, 1000):
        df[f"curve_train_{526 + n}"] = df.key.isin(curve_split(df, n)[0].key)
    df["curve_test"] = df.key.isin(curve_split(df, 500)[1].key)
    return df.drop(columns=["img"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    OUT.mkdir(exist_ok=True)
    df = splits(pd.read_parquet(DATA / "charts.parquet"))
    assert df.curve_test.sum() == 510 and df.in_synth_training.sum() == 11_997
    assert df.curve_train_1026.sum() >= 1026 and df.curve_train_1526.sum() >= 1526
    df.to_parquet(OUT / "charts.parquet", index=False)
    df.to_csv(OUT / "charts.csv", index=False)
    for v in ("v2", "v3"):
        lab = pd.read_parquet(DATA / f"charts_{v}.parquet")
        lab.drop(columns=[c for c in ("img",) if c in lab]).to_parquet(OUT / f"charts_{v}.parquet", index=False)
    shutil.copy(DATA / "synth_sample.json", OUT / "synth_sample.json")
    shutil.copy(ROOT / "X_y.md", OUT / "X_y.md")
    log.info("%d charts → %s", len(df), OUT)


if __name__ == "__main__":
    main()
