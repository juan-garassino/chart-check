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

LABELS = ["misrepresentation", "3d", "truncated axis", "inappropriate use of pie chart", "inconsistent tick intervals",
          "dual axis", "inconsistent binning size", "discretized continuous variable", "inappropriate use of line chart",
          "inappropriate item order", "inverted axis", "inappropriate axis range"]
TARGETS = ["misleading", *LABELS]
SIZE = int(os.getenv("SIZE", "224"))
PRESET = os.getenv("PRESET", "efficientnet_b0_ra_imagenet")
TAG = os.getenv("TAG", "")  # prefix for output files, e.g. "b3bal_"
BALANCE = os.getenv("BALANCE", "0") == "1"  # weight real charts so misleading and clean count equally inside each website
EPOCHS = int(os.getenv("EPOCHS", "8"))
LR = float(os.getenv("LR", "1e-4"))
SEED = 42
OUT = Path("/out/ft")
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


def dataset(df: pd.DataFrame, train: bool, augment: bool = False, batch: int = int(os.getenv("BATCH", "32")), weights: np.ndarray | None = None):
    import tensorflow as tf
    paths = ("data/img/" + df.img).to_numpy()
    y = df[TARGETS].to_numpy(np.float32)
    w = weights if weights is not None else np.ones(len(df), np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, y, w))

    def read(p, t, w):
        x = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), (SIZE, SIZE))
        return x, t, w

    def realism(x, t, w):  # synthetic charts look too clean: compress, blur a little, shift colours. No flips: axes keep their meaning.
        x = tf.image.random_jpeg_quality(tf.cast(x, tf.uint8), 30, 95)
        x = tf.cast(x, tf.float32)
        x = tf.image.random_brightness(x, 20.0)
        x = tf.image.random_contrast(x, 0.8, 1.2)
        scale = tf.random.uniform([], 0.6, 1.0)
        small = tf.cast(tf.cast(SIZE, tf.float32) * scale, tf.int32)
        x = tf.image.resize(tf.image.resize(x, (small, small)), (SIZE, SIZE))
        return tf.clip_by_value(x, 0, 255), t, w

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
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(TARGETS), activation="sigmoid", name="heads")(x)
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
    inp = keras.Input((SIZE, SIZE, 3))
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
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(len(TARGETS), activation="sigmoid", name="heads", dtype="float32")(x)
    model = keras.Model(inp, out)
    if weights:
        model.load_weights(weights)
    return model


def fit(model, train_df, epochs, lr, augment=False, balance=False):
    import keras
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=1e-4), loss="binary_crossentropy")
    w = site_weights(train_df) if balance else None
    model.fit(dataset(train_df, True, augment, weights=w), epochs=epochs, verbose=2)
    return model


def predict(model, df) -> np.ndarray:
    import tensorflow as tf
    return model.predict(dataset(df, False).map(lambda x, t, w: x), verbose=0)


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
    log.info("device: %s", require_gpu())
    if os.getenv("MIXED") == "1":  # bfloat16 compute: a 400M-parameter ViT fits a 24 GB card and runs ~2x faster
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
    keras.utils.set_random_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet("data/charts.parquet")
    synth = df[df.source == "synth"]
    report, t0 = {}, time.perf_counter()

    # stage A: ImageNet → synthetic (realism augmentation), once, shared by every fold
    pre = OUT / f"pretrained_synth_{TAG}.weights.h5"
    if "synth" not in os.getenv("VARIANTS", "imagenet,synth"):
        pre = None
    pre_epochs, pre_lr = (8, 1e-3) if PRESET == "scratch" else (3, 3e-4)  # from scratch needs more steps
    model = fit(build(), synth[synth.official != "val"], epochs=pre_epochs, lr=pre_lr, augment=True) if pre else None
    if pre:
        model.save_weights(pre)
        sv = synth[synth.official == "val"]
        report["synthetic_val_mean_bce"] = float(keras.ops.convert_to_numpy(keras.losses.binary_crossentropy(sv[TARGETS].to_numpy(np.float32), predict(model, sv))).mean())
    report["pretrain_seconds"] = time.perf_counter() - t0
    log.info("pretrained on synthetic in %.0f s", report["pretrain_seconds"])

    variants = {"imagenet": None, "synth": pre}
    curated = os.getenv("CURATED") == "1"
    if curated:  # dataset v2: curated targets on training rows, broken images left out of training; test unchanged
        df = pd.read_parquet("data/charts_v2.parquet")
    for track in os.getenv("TRACKS", "t1,t2").split(","):
        tr, te = df[df[track] == "train"], df[df[track] == "test"]
        if curated:
            tr = tr[~tr.broken].copy()
            for t in TARGETS:
                tr[t] = tr[f"{t}__c"]
        for variant in os.getenv("VARIANTS", "imagenet,synth").split(","):
            w = variants[variant]
            oof = np.zeros((len(tr), len(TARGETS)), np.float32)
            for k in range(5):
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
