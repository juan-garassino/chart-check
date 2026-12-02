"""GPU job: the team's challenger. EfficientNetB0 (ImageNet, KerasHub) fine-tuned end to end, sigmoid outputs, BCE.
Also SigLIP so400m (PRESET=siglip_so400m_patch14_384 SIZE=384 MIXED=1): its image tower fine-tuned the same way.

Outputs: 13 sigmoids = "misleading" + the 12 labels. Two variants, compared fold by fold on real charts:
  imagenet   ImageNet weights → real charts
  synth      ImageNet → synthetic charts (realism augmentation) → real charts
For each track (t1 = as on the slides, t2 = more real data): out-of-fold predictions on its training charts (grouped
5-fold), then a final model on all its training charts → predictions on its test charts. Saves the final t1 models for
the API and Grad-CAM. Output in /out/ft/.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ALL_LABELS = ["misrepresentation", "3d", "truncated axis", "inappropriate use of pie chart", "inconsistent tick intervals",
          "dual axis", "inconsistent binning size", "discretized continuous variable", "inappropriate use of line chart",
          "inappropriate item order", "inverted axis", "inappropriate axis range"]
DROP_LABELS = [s.strip() for s in os.getenv("DROP_LABELS", "").split(",") if s.strip()]  # same rule as ml_logic/data.py
assert not set(DROP_LABELS) - set(ALL_LABELS), f"unknown DROP_LABELS: {DROP_LABELS}"
LABELS = [lab for lab in ALL_LABELS if lab not in DROP_LABELS]
TARGETS = ["misleading", *LABELS]
SIZE = int(os.getenv("SIZE", "224"))
PRESET = os.getenv("PRESET", "efficientnet_b0_ra_imagenet")
TAG = os.getenv("TAG", "")  # prefix for output files, e.g. "b3bal_"
BALANCE = os.getenv("BALANCE", "0") == "1"  # weight real charts so misleading and clean count equally inside each website
EPOCHS = int(os.getenv("EPOCHS", "8"))
LR = float(os.getenv("LR", "1e-4"))
SEED = int(os.getenv("SEED", "42"))
# OCR=1: a second input, the 12 OCR axis features of chartcheck/ocr.py (data/ocr/axis_features.npy, rows of
# charts.parquet), through Dense(32) and concatenated with the image features before the output layer: trained end to end
# OCR=boxes: the raw box set instead (data/ocr/boxes.npy, 64 boxes x 7 per chart, last column = 1 for a real box):
# the same small Dense network on every box, a mean over the real boxes only, then Dense(32): no hand-written rules
# OCR=layout: the box set + each box's text as a vector (data/ocr/layout.npy, 64 x (6 + 32 + 1), chartcheck/box_text.py):
# per-box Dense, then self-attention between the boxes (order and neighbours become visible), then the masked mean
OCR_MODE = os.getenv("OCR", "0")
OCR = OCR_MODE in ("1", "boxes", "layout")
OCR_X = None  # standardised on each track's training charts, set in main()
# OCR_AUX=1 (boxes / layout): a second output on the OCR branch only, 4 axis facts that synthetic charts know. Pretraining on
# the OCR'd synthetic charts learns them (teaches the branch to read axes); fine-tuning on real charts keeps the head
# with loss weight 0 (real charts have no axis metadata)
OCR_AUX = os.getenv("OCR_AUX") == "1"
AUX_COLS = ["aux_y_starts_above_0", "aux_y_inverted", "aux_uneven_ticks", "aux_two_y_axes"]
# AUX=joint: the same 4 axis facts as a second output on the joint features (image + OCR), for EVERY model, image only
# included: on synthetic charts every model learns the same 13 + 4 targets (the fair setups, compare_setups.py)
AUX_JOINT = os.getenv("AUX") == "joint"
HAS_AUX = OCR_AUX or AUX_JOINT
# STAGE=pretrain: only train on the synthetic charts (setup B, "synthetic only", the paper's protocol: no real chart seen),
# predict every real chart with that network, and hand the weights on as /out/pre_<TAG>.tar (data/pre/…) for setup C.
# PRETRAINED=data/pre/<file>.weights.h5: setup C, start from that network instead of training stage A again.
STAGE = os.getenv("STAGE", "")
PRETRAINED = os.getenv("PRETRAINED", "")
OUT = Path(os.getenv("OUT_ROOT", "/out")) / "ft"  # OUT_ROOT for a local smoke run
SMOKE = int(os.getenv("SMOKE", "0"))  # SMOKE=n: a few charts per group, to check the code paths on a CPU
log = logging.getLogger("finetune")


def site_weights(df: pd.DataFrame) -> np.ndarray:
    """Each (website, misleading?) cell gets the same total weight; one-class websites (all misleading) count half a cell,
    so the website alone can't explain the label."""
    big = {"64.media.tumblr.com", "i.redd.it", "raw.githubusercontent.com", "i.imgur.com"}
    site = df.site.where(df.site.isin(big), "other")
    cell = site + "|" + df.misleading.astype(str)
    n_cell, n_site_classes = cell.map(cell.value_counts()), site.map(df.groupby(site).misleading.nunique())
    w = 1.0 / n_cell * np.where(n_site_classes == 1, 0.5, 1.0)
    return (w / w.mean()).to_numpy(np.float32)


def realism_image(x):
    """Synthetic charts look too clean: compress, blur a little, shift colours. No flips: axes keep their meaning."""
    import tensorflow as tf
    x = tf.image.random_jpeg_quality(tf.cast(x, tf.uint8), 30, 95)
    x = tf.cast(x, tf.float32)
    x = tf.image.random_brightness(x, 20.0)
    x = tf.image.random_contrast(x, 0.8, 1.2)
    scale = tf.random.uniform([], 0.6, 1.0)
    small = tf.cast(tf.cast(SIZE, tf.float32) * scale, tf.int32)
    x = tf.image.resize(tf.image.resize(x, (small, small)), (SIZE, SIZE))
    return tf.clip_by_value(x, 0, 255)


def dataset(df: pd.DataFrame, train: bool, augment: bool = False, batch: int = int(os.getenv("BATCH", "32")), weights: np.ndarray | None = None):
    import tensorflow as tf
    paths = ("data/img/" + df.img).to_numpy()
    y = df[TARGETS].to_numpy(np.float32)
    if HAS_AUX:
        y = {"heads": y, "aux": df[AUX_COLS].fillna(0).to_numpy(np.float32)}
    w = weights if weights is not None else np.ones(len(df), np.float32)
    if OCR:  # two inputs, by name: {"image", "ocr"}
        ds = tf.data.Dataset.from_tensor_slices(({"image": paths, "ocr": OCR_X[df.index.to_numpy()]}, y, w))

        def read(x, t, w):
            return {"image": tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(x["image"]), channels=3), (SIZE, SIZE)), "ocr": x["ocr"]}, t, w
        ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).cache()
        if train:
            ds = ds.shuffle(4096, seed=SEED)
            if augment:  # the same realism augmentation as the image-only path (on the image; the OCR input is fixed)
                ds = ds.map(lambda x, t, w: ({"image": realism_image(x["image"]), "ocr": x["ocr"]}, t, w), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    ds = tf.data.Dataset.from_tensor_slices((paths, y, w))

    def read(p, t, w):
        x = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), (SIZE, SIZE))
        return x, t, w

    def realism(x, t, w):
        return realism_image(x), t, w

    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if train:
        ds = ds.shuffle(4096, seed=SEED)
        if augment:
            ds = ds.map(realism, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def build_scratch():
    """A small CNN with random initial weights: the "machine learning from scratch" rung of the ladder."""
    import keras
    from keras import layers
    inp = keras.Input((SIZE, SIZE, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    joint = x
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(TARGETS), activation="sigmoid", name="heads")(x)
    if AUX_JOINT:  # the same 4 axis facts as every other model (fair setups)
        return keras.Model(inp, {"heads": out, "aux": layers.Dense(len(AUX_COLS), activation="sigmoid", name="aux")(joint)})
    return keras.Model(inp, out)


def build(weights=None):
    import keras
    import keras_hub
    if PRESET == "scratch":
        model = build_scratch()
        if weights:
            model.load_weights(weights)
        return model
    conv = keras_hub.layers.ImageConverter.from_preset(PRESET)
    backbone = keras_hub.models.Backbone.from_preset(PRESET)
    inp = keras.Input((SIZE, SIZE, 3), name="image")
    if hasattr(backbone, "vision_encoder"):  # SigLIP / CLIP: two towers, fine-tune the image tower only
        enc = backbone.vision_encoder
        n_open = int(os.getenv("UNFREEZE", "0"))
        if n_open:  # train only the last n_open transformer blocks (+ final norm and head): fits a 24 GB card
            import re
            blocks = sorted({int(m.group(1)) for l in enc._flatten_layers() if (m := re.search(r"encoder_block_(\d+)$", l.name))})
            keep = set(blocks[-n_open:])
            for l in enc._flatten_layers(include_self=False):
                m = re.search(r"encoder_block_(\d+)$", l.name)
                if m:
                    l.trainable = int(m.group(1)) in keep
                elif "embedding" in l.name:
                    l.trainable = False
            log.info("SigLIP: %d blocks, training the last %d", len(blocks), n_open)
        x = enc(conv(inp))
        if len(x.shape) == 3:  # token sequence → mean over tokens
            x = keras.ops.mean(x, axis=1)
    else:
        x = keras.layers.GlobalAveragePooling2D()(backbone(conv(inp)))
    inputs = inp
    if OCR_MODE == "1":  # the 12 OCR features join the image features before the last layer
        ocr_in = keras.Input((OCR_X.shape[1],), name="ocr")
        x = keras.layers.Concatenate()([x, keras.layers.Dense(32, activation="relu", name="ocr_dense")(ocr_in)])
        inputs = {"image": inp, "ocr": ocr_in}
    elif OCR_MODE in ("boxes", "layout"):  # any number of boxes → one vector: per-box network, then the mean over the real boxes

        class MaskedMean(keras.layers.Layer):
            def call(self, h, present):
                return keras.ops.sum(h * keras.ops.cast(present, h.dtype), axis=1) / (keras.ops.sum(keras.ops.cast(present, h.dtype), axis=1) + 1.0)

        ocr_in = keras.Input(OCR_X.shape[1:], name="ocr")  # boxes (64, 7) or layout (64, 39); last column = present
        present = ocr_in[:, :, -1:]
        if OCR_MODE == "boxes":
            h = keras.layers.Dense(32, activation="relu", name="box_dense_1")(ocr_in[:, :, :-1])
            h = keras.layers.Dense(32, activation="relu", name="box_dense_2")(h)
        else:  # layout: every box can look at every other real box
            h = keras.layers.Dense(64, activation="relu", name="box_dense_1")(ocr_in[:, :, :-1])
            real = keras.ops.squeeze(present, -1) > 0.5
            mask = keras.ops.logical_and(keras.ops.expand_dims(real, 1), keras.ops.expand_dims(real, 2))
            a = keras.layers.MultiHeadAttention(num_heads=2, key_dim=32, name="box_attention")(h, h, attention_mask=mask)
            h = keras.layers.LayerNormalization(name="box_norm")(h + a)
            h = keras.layers.Dense(32, activation="relu", name="box_dense_2")(h)
        z = keras.layers.Dense(32, activation="relu", name="ocr_dense")(MaskedMean(name="mean_over_boxes")(h, present))
        x = keras.layers.Concatenate()([x, z])
        inputs = {"image": inp, "ocr": ocr_in}
    joint = x
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(len(TARGETS), activation="sigmoid", name="heads", dtype="float32")(x)
    if AUX_JOINT:
        aux = keras.layers.Dense(len(AUX_COLS), activation="sigmoid", name="aux", dtype="float32")(joint)
        model = keras.Model(inputs, {"heads": out, "aux": aux})
    elif OCR_AUX:
        assert OCR_MODE in ("boxes", "layout"), "OCR_AUX needs OCR=boxes or OCR=layout"
        aux = keras.layers.Dense(len(AUX_COLS), activation="sigmoid", name="aux", dtype="float32")(z)
        model = keras.Model(inputs, {"heads": out, "aux": aux})
    else:
        model = keras.Model(inputs, out)
    if weights:
        model.load_weights(weights)
    return model


def fit(model, train_df, epochs, lr, augment=False, balance=False, aux_weight=0.0):
    import keras
    if HAS_AUX:
        model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=1e-4), loss={"heads": "binary_crossentropy", "aux": "binary_crossentropy"},
                      loss_weights={"heads": 1.0, "aux": aux_weight})
    else:
        model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=1e-4), loss="binary_crossentropy")
    w = site_weights(train_df) if balance else None
    model.fit(dataset(train_df, True, augment, weights=w), epochs=epochs, verbose=2)
    return model


def predict(model, df) -> np.ndarray:
    import tensorflow as tf
    out = model.predict(dataset(df, False).map(lambda x, t, w: x), verbose=0)
    return out["heads"] if isinstance(out, dict) else out


def curve_split(df: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Learning curve (TRACKS=curve500,curve1000): the paper's 526 training charts + the first n of the 1,553 charts
    track 2 moved out of the paper's test (whole near-duplicate groups, fixed random order, so 500 ⊂ 1000 ⊂ all).
    Test: the charts in both tests (520) minus 2 near-duplicates of the paper's training charts; the same for every point."""
    moved = df[df.t1.eq("test") & df.t2.eq("train")]
    order = pd.Series(range(moved.group.nunique()), index=moved.group.drop_duplicates().sample(frac=1, random_state=0))
    moved = moved.assign(_o=moved.group.map(order)).sort_values(["_o", "key"])
    cum = moved.groupby("_o", sort=True).size().cumsum()
    take = moved[moved._o.isin(cum.index[: int((cum < n).sum()) + 1])].drop(columns="_o")
    base = df[df.t1.eq("train")]
    te = df[df.t1.eq("test") & df.t2.eq("test")]
    return pd.concat([base, take]), te[~te.group.isin(base.group)]  # no near-duplicate of a training chart in the test


def rules_features(ref: np.ndarray) -> np.ndarray:
    """The 12 OCR rule features, standardised on the reference charts `ref` (the charts being trained on).
    "not found" ≠ 0: an axis the OCR did not find gets the average of the reference charts where it was found;
    the flags has_y_ticks / has_x_ticks (columns 0 and 6) keep saying what was missing."""
    A = np.load("data/ocr/axis_features.npy").astype(np.float32).copy()
    for flag, cols in ((0, [1, 2, 3, 4, 5, 11]), (6, [7])):
        found = ref[A[ref, flag] == 1]
        if len(found):
            A[np.ix_(A[:, flag] == 0, cols)] = A[np.ix_(found, cols)].mean(0)
    mu, sd = A[ref].mean(0), A[ref].std(0) + 1e-6
    log.info("OCR features: y axis found on %.0f%% of the reference charts", 100 * A[ref, 0].mean())
    return (A - mu) / sd


def require_gpu() -> str:
    """Stop at once on a pod without a usable GPU (a CPU run costs the same per hour and takes 20x longer)."""
    import keras
    if keras.backend.backend() == "torch":
        import torch
        ok, name = torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    else:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        ok, name = bool(gpus), str(gpus)
    if not ok:
        raise SystemExit(f"no GPU visible to {keras.backend.backend()}: stopping")
    return f"{keras.backend.backend()} on {name}"


def main() -> None:
    import keras
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log.info("device: %s", "CPU smoke run" if SMOKE else require_gpu())
    if os.getenv("MIXED") == "1":  # bfloat16 compute: a 400M-parameter ViT fits a 24 GB card and runs ~2x faster
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
    keras.utils.set_random_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet("data/charts.parquet")
    synth = df[df.source == "synth"]
    report, t0 = {}, time.perf_counter()

    global OCR_X
    if OCR_MODE in ("boxes", "layout"):  # the same for every track (no standardisation): load before stage A
        OCR_X = np.load("data/ocr/boxes.npy" if OCR_MODE == "boxes" else "data/ocr/layout.npy").astype(np.float32)
        assert len(OCR_X) == len(df) and (df.index.to_numpy() == np.arange(len(df))).all(), "OCR rows must match charts.parquet"
        if Path("data/ocr/read.npy").exists():  # pretrain only on synthetic charts the OCR has read
            synth = synth[np.load("data/ocr/read.npy")[synth.index]]
        log.info("OCR %s: %s, synthetic charts for pretraining: %d", OCR_MODE, OCR_X.shape, len(synth))
    if STAGE == "pretrain" or PRETRAINED:  # the fair setups: every model sees every synthetic chart, OCR'd or not
        synth = df[df.source == "synth"]
        if OCR:
            read = np.load("data/ocr/read.npy")
            if SMOKE:
                synth = synth[read[synth.index]]
            assert read[synth.index].all(), f"{(~read[synth.index]).sum()} synthetic charts not OCR'd: merge the rest first"
    if SMOKE:
        synth = synth.groupby("official").head(SMOKE)
        real = df[df.source == "real"]
        keep = set(real.groupby(["t1", "t1_fold"], dropna=False).head(2).index) | set(real.groupby(["t2", "t2_fold"], dropna=False).head(2).index)
        df = df.loc[sorted(keep | set(synth.index))]
        log.info("SMOKE: %d charts", len(df))
    if OCR_MODE == "1" and STAGE == "pretrain":
        OCR_X = rules_features(synth.index[synth.official != "val"].to_numpy())  # synthetic training charts: no real chart
    # stage A: ImageNet → synthetic (realism augmentation), once, shared by every fold
    pre = OUT / f"pretrained_synth_{TAG}.weights.h5"
    if "synth" not in os.getenv("VARIANTS", "imagenet,synth"):
        pre = None
    pre_epochs, pre_lr = (8, 1e-3) if PRESET == "scratch" else (3, 3e-4)  # from scratch needs more steps
    pre_epochs, pre_lr = int(os.getenv("PRE_EPOCHS", pre_epochs)), float(os.getenv("PRE_LR", pre_lr))
    if PRETRAINED:
        pre, model = Path(PRETRAINED), None
        assert pre.exists(), f"PRETRAINED weights not found: {pre}"
        log.info("setup C: starting from %s (no stage A here)", pre)
    else:
        model = fit(build(), synth[synth.official != "val"], epochs=pre_epochs, lr=pre_lr, augment=True, aux_weight=1.0) if pre else None
    if model is not None:
        model.save_weights(pre)
        sv = synth[synth.official == "val"]
        report["synthetic_val_mean_bce"] = float(keras.ops.convert_to_numpy(keras.losses.binary_crossentropy(sv[TARGETS].to_numpy(np.float32), predict(model, sv))).mean())
    report["pretrain_seconds"] = time.perf_counter() - t0
    log.info("pretrained on synthetic in %.0f s (%d synthetic training charts)", report["pretrain_seconds"], (synth.official != "val").sum())
    if STAGE == "pretrain":  # setup B: this network has seen no real chart; score every real chart with it
        sv = synth[synth.official == "val"]
        np.save(OUT / f"synthval_{TAG}synthonly.npy", predict(model, sv))
        np.save(OUT / "rows_synthval.npy", sv.index.to_numpy())
        for track in os.getenv("TRACKS", "t1,t2").split(","):
            tr, te = df[df[track] == "train"], df[df[track] == "test"]
            np.save(OUT / f"oof_{track}_{TAG}synthonly.npy", predict(model, tr))  # not trained on these: a plain prediction
            np.save(OUT / f"test_{track}_{TAG}synthonly.npy", predict(model, te))
            np.save(OUT / f"rows_{track}_train.npy", tr.index.to_numpy())
            np.save(OUT / f"rows_{track}_test.npy", te.index.to_numpy())
        import tarfile
        with tarfile.open(OUT.parent / f"pre_{TAG}.tar", "w") as t:  # → gs://…/data/pre_<TAG>.tar for setup C
            t.add(pre, arcname=f"data/pre/{pre.name}")
        pre.unlink()
        report["synthetic_training_charts"] = int((synth.official != "val").sum())
        (OUT / "report.json").write_text(json.dumps(report, indent=2))
        log.info("setup B done: %.0f s", time.perf_counter() - t0)
        return

    variants = {"imagenet": None, "synth": pre}
    curated = os.getenv("CURATED") == "1"
    if curated:  # dataset v2: curated targets on training rows, broken images left out of training; test unchanged
        df = pd.read_parquet("data/charts_v2.parquet")
    for track in os.getenv("TRACKS", "t1,t2").split(","):
        curve = track.startswith("curve")
        tr, te = curve_split(df, int(track[5:])) if curve else (df[df[track] == "train"], df[df[track] == "test"])
        if curve:
            log.info("%s: %d training charts (526 + %d moved), %d test charts", track, len(tr), len(tr) - 526, len(te))
        if OCR_MODE in ("boxes", "layout"):
            log.info("OCR %s: median %d boxes per training chart", OCR_MODE, np.median(OCR_X[tr.index, :, -1].sum(1)))
        elif OCR:
            OCR_X = rules_features(tr.index.to_numpy())  # training charts only
        if curated:
            tr = tr[~tr.broken].copy()
            for t in TARGETS:
                tr[t] = tr[f"{t}__c"]
        for variant in os.getenv("VARIANTS", "imagenet,synth").split(","):
            w = variants[variant]
            oof = np.zeros((len(tr), len(TARGETS)), np.float32)
            for k in ([] if curve else range(5)):  # the curve needs only the final model (caught and Hit@2 use no threshold)
                f_tr, f_va = tr[tr[f"{track}_fold"] != k], tr[tr[f"{track}_fold"] == k]
                m = fit(build(w), f_tr, epochs=EPOCHS, lr=LR, balance=BALANCE)
                oof[(tr[f"{track}_fold"] == k).to_numpy()] = predict(m, f_va)
                keras.backend.clear_session()
            np.save(OUT / f"oof_{track}_{TAG}{variant}.npy", oof)
            m = fit(build(w), tr, epochs=EPOCHS, lr=LR, balance=BALANCE)
            np.save(OUT / f"test_{track}_{TAG}{variant}.npy", predict(m, te))
            if track == "t1" and os.getenv("SAVE_MODEL", "1") == "1":  # a fine-tuned SigLIP is 1.7 GB: SAVE_MODEL=0
                m.save(OUT / f"model_{track}_{TAG}{variant}.keras")
            keras.backend.clear_session()
            report[f"{track}_{variant}_seconds"] = time.perf_counter() - t0
            log.info("%s %s done (%.0f s)", track, variant, time.perf_counter() - t0)
            np.save(OUT / f"rows_{track}_train.npy", tr.index.to_numpy())
            np.save(OUT / f"rows_{track}_test.npy", te.index.to_numpy())
            (OUT / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
