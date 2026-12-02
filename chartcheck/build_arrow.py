"""Arrow datasets for the team bucket: the same charts, labels and splits as every report, ready to filter and mix.

  real/          DatasetDict: all, track1_train, track1_test, track2_train, track2_test,
                 curve_train_1026, curve_train_1526, curve_test
  synth_13855/   DatasetDict: train (11,997, our synthetic training charts), val (1,858)
  synth_all/     DatasetDict: Misviz-synth's own splits for all 57,665 (train, train_small, val, dev, test)

Images: our preprocessing for every chart (transparency → white, padded to a white square, 448 × 448, JPEG 90).
The 44k synthetic charts not in our sample are read straight from the Misviz-synth archive (data/unpacked).

    PYTHONPATH=. uv run --with datasets python -m chartcheck.build_arrow     → data/arrow/
"""
from __future__ import annotations

import io
import json
import logging
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from chartcheck.ml_logic.data import ALL_LABELS, AUX, DATA, axis_attributes, standardise

log = logging.getLogger("build_arrow")
OUT = DATA / "arrow"
IMG_ALL = DATA / "img_synth_all"
AXIS_ALL = DATA / "raw" / "synth_axis_all"
TAR = DATA / "unpacked" / "data" / "misviz_synth" / "vis_output.tar.gz"
REAL_SPLITS = {"track1_train": ("t1", "train"), "track1_test": ("t1", "test"), "track2_train": ("t2", "train"),
               "track2_test": ("t2", "test")}


def _job(args):
    data, dst = args
    standardise(io.BytesIO(data), dst)


def extract_all_synth(meta: list[dict]) -> None:
    """Every synthetic chart → IMG_ALL/s<index>.jpg; reuse the 13,855 already in data/img."""
    IMG_ALL.mkdir(exist_ok=True)
    AXIS_ALL.mkdir(parents=True, exist_ok=True)
    by_png = {Path(r["image_path"]).name: i for i, r in enumerate(meta)}
    by_axis = {Path(r["axis_data_path"]).name: i for i, r in enumerate(meta)}
    for i in range(len(meta)):
        src = DATA / "img" / f"s{i:05d}.jpg"
        if src.exists() and not (IMG_ALL / src.name).exists():
            shutil.copy2(src, IMG_ALL / src.name)
    todo = {i for i in range(len(meta)) if not (IMG_ALL / f"s{i:05d}.jpg").exists()}
    log.info("%d synthetic charts to preprocess from the archive", len(todo))
    batch, done = [], 0
    with tarfile.open(TAR, "r|gz") as tar, ProcessPoolExecutor(3) as pool:
        for m in tar:
            name = Path(m.name).name
            if not m.isfile():
                continue
            if name in by_axis and not (AXIS_ALL / name).exists():
                (AXIS_ALL / name).write_bytes(tar.extractfile(m).read())
            elif name in by_png and by_png[name] in todo:
                batch.append((tar.extractfile(m).read(), IMG_ALL / f"s{by_png[name]:05d}.jpg"))
                if len(batch) == 512:
                    list(pool.map(_job, batch, chunksize=32))
                    done += len(batch)
                    batch = []
                    if done % 5120 == 0:
                        log.info("preprocessed %d / %d", done, len(todo))
        list(pool.map(_job, batch, chunksize=32))
    missing = [i for i in range(len(meta)) if not (IMG_ALL / f"s{i:05d}.jpg").exists()]
    assert not missing, f"{len(missing)} synthetic charts missing, e.g. {missing[:5]}"


def labels_from(df: pd.DataFrame, suffix: str = "") -> pd.Series:
    return df.apply(lambda r: [lab for lab in ALL_LABELS if r[lab + suffix] == 1], axis=1)


def to_dataset(rows: pd.DataFrame, img_dir: Path, features):
    from datasets import Dataset

    def gen():
        for r in rows.to_dict("records"):
            r["image"] = {"bytes": (img_dir / f"{r['key']}.jpg").read_bytes(), "path": f"{r['key']}.jpg"}
            yield r
    return Dataset.from_generator(gen, features=features)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from datasets import ClassLabel, DatasetDict, Features, Image, Sequence, Value  # noqa: F401

    meta = json.loads((DATA / "misviz_synth.json").read_text(encoding="utf8"))
    extract_all_synth(meta)
    pub = pd.read_parquet(DATA / "public" / "charts.parquet")  # charts.parquet + split columns (export_public)
    v2, v3 = pd.read_parquet(DATA / "charts_v2.parquet"), pd.read_parquet(DATA / "charts_v3.parquet")
    pub["misleader"] = pub.labels.map(list)
    pub["misleader_v2"] = labels_from(v2, "__c").to_numpy()
    pub["misleader_v3"] = labels_from(v3, "__c").to_numpy()
    pub["is_misleading"] = pub.misleading.astype(int)
    pub["chart_type"] = pub.chart_type.map(list)
    lists = {"chart_type": Sequence(Value("string")), "misleader": Sequence(Value("string")),
             "misleader_v2": Sequence(Value("string")), "misleader_v3": Sequence(Value("string"))}
    OUT.mkdir(exist_ok=True)

    # real
    real = pub[pub.source == "real"].copy()
    cols = ["key", "misviz_index", "official", "chart_type", "misleader", "misleader_v2", "misleader_v3", "is_misleading",
            "site", "group", "t1", "t2", "t1_fold", "t2_fold", "curve_train_1026", "curve_train_1526", "curve_test"]
    f = Features({"image": Image(), "key": Value("string"), "misviz_index": Value("int32"), "official": Value("string"), **lists,
                  "is_misleading": Value("int8"), "site": Value("string"), "group": Value("int32"), "t1": Value("string"),
                  "t2": Value("string"), "t1_fold": Value("int8"), "t2_fold": Value("int8"), "curve_train_1026": Value("bool"),
                  "curve_train_1526": Value("bool"), "curve_test": Value("bool")})
    real = real[cols]
    parts = {"all": real, **{k: real[real[c] == v] for k, (c, v) in REAL_SPLITS.items()},
             **{k: real[real[k]] for k in ("curve_train_1026", "curve_train_1526", "curve_test")}}
    DatasetDict({k: to_dataset(v, DATA / "img", f) for k, v in parts.items()}).save_to_disk(OUT / "real", max_shard_size="200MB")
    log.info("real: %s", {k: len(v) for k, v in parts.items()})

    # synthetic: every chart, Misviz-synth's own splits; aux axis facts read from the archive's axis files
    syn = pd.DataFrame({"key": [f"s{i:05d}" for i in range(len(meta))], "misviz_index": range(len(meta)),
                        "official": [r["split"] for r in meta], "chart_type": [list(r["chart_type"]) for r in meta],
                        "misleader": [list(r["misleader"]) for r in meta], "table_id": [r["table_id"] for r in meta]})
    syn["is_misleading"] = syn.misleader.str.len().gt(0).astype(int)
    aux = pd.DataFrame([axis_attributes(AXIS_ALL / Path(r["axis_data_path"]).name) for r in meta])
    syn = pd.concat([syn, aux], axis=1)
    sample = pub[pub.source == "synth"].set_index("key")
    syn["in_sample"] = syn.key.isin(sample.index)
    syn["in_synth_training"] = syn.key.map(sample.in_synth_training).fillna(False).astype(bool)
    fs = Features({"image": Image(), "key": Value("string"), "misviz_index": Value("int32"), "official": Value("string"),
                   "chart_type": Sequence(Value("string")), "misleader": Sequence(Value("string")), "table_id": Value("string"),
                   "is_misleading": Value("int8"), **{a: Value("int8") for a in AUX}, "in_sample": Value("bool"),
                   "in_synth_training": Value("bool")})
    order = ["key", "misviz_index", "official", "chart_type", "misleader", "table_id", "is_misleading", *AUX, "in_sample", "in_synth_training"]
    syn = syn[order]
    DatasetDict({s: to_dataset(syn[syn.official == s], IMG_ALL, fs) for s in ("train", "train_small", "val", "dev", "test")}) \
        .save_to_disk(OUT / "synth_all", max_shard_size="500MB")
    DatasetDict({"train": to_dataset(syn[syn.in_synth_training], IMG_ALL, fs),
                 "val": to_dataset(syn[syn.in_sample & ~syn.in_synth_training], IMG_ALL, fs)}) \
        .save_to_disk(OUT / "synth_13855", max_shard_size="500MB")
    log.info("synthetic: all %d, sample train %d val %d", len(syn), syn.in_synth_training.sum(),
             (syn.in_sample & ~syn.in_synth_training).sum())


if __name__ == "__main__":
    main()
