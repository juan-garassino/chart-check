"""GPU job: the embedding bank. One file per encoder, rows in the order of data/charts.parquet.

Encoders (KerasHub presets, ImageNet / web-scale pretrained, frozen): EfficientNetB0 (the team's baseline), EfficientNetB3
(larger input), CLIP ViT-B/32 and ViT-L/14-336 (her alternative), SigLIP so400m/384, DINOv2 base. One failing encoder
does not stop the others. Output: /out/emb/<name>.npy + /out/emb/<name>.json (seconds, shape).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ENCODERS = {  # name: (preset, batch)
    "effb0": ("efficientnet_b0_ra_imagenet", 64),
    "effb3": ("efficientnet_b3_ra2_imagenet", 32),
    "clip_b32": ("clip_vit_base_patch32", 64),
    "clip_l336": ("clip_vit_large_patch14_336", 16),
    "siglip_so400m": ("siglip_so400m_patch14_384", 16),
    "dinov2_base": ("dinov2_base", 16),
}
OUT = Path("/out/emb")
log = logging.getLogger("embed")


def no_grad():
    import contextlib
    import keras
    if keras.backend.backend() == "torch":
        import torch
        return torch.no_grad()
    return contextlib.nullcontext()


def free_gpu() -> None:
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def load(paths: list[Path]) -> np.ndarray:
    return np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) for p in paths])


def embed_fn(preset: str):
    import keras
    import keras_hub
    conv = keras_hub.layers.ImageConverter.from_preset(preset)
    model = keras_hub.models.Backbone.from_preset(preset)
    if hasattr(model, "get_vision_embeddings"):
        return lambda x: keras.ops.convert_to_numpy(model.get_vision_embeddings(conv(x)))

    def f(x):
        y = model(conv(x))
        if isinstance(y, dict):  # some backbones return several outputs
            y = y.get("sequence_output", y.get("pooled_output", next(iter(y.values()))))
        y = keras.ops.convert_to_numpy(y)
        return y.mean(axis=(1, 2)) if y.ndim == 4 else y[:, 0] if y.ndim == 3 else y  # CNN: average pool; ViT: class token
    return f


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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log.info("device: %s", require_gpu())
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet("data/charts.parquet")
    paths = [Path("data/img") / p for p in df.img]
    wanted = os.getenv("ENCODERS", ",".join(ENCODERS)).split(",")
    if os.getenv("CROPS") == "1":  # zoomed views: 4 full-resolution quadrants per real chart (data/crops/<key>_q<i>.jpg)
        keys = df[df.source == "real"].key.tolist()
        jobs = [(f"{n}_q{q}", ENCODERS[n], [Path("data/crops") / f"{k}_q{q}.jpg" for k in keys]) for n in wanted for q in range(4)]
    else:
        jobs = [(n, ENCODERS[n], paths) for n in wanted]
    for name, (preset, batch), paths in jobs:
        t0 = time.perf_counter()
        try:
            f = embed_fn(preset)
            with no_grad():  # inference only: on the torch backend a direct call would keep the autograd graph
                parts = [f(load(paths[k:k + batch])) for k in range(0, len(paths), batch)]
            E = np.concatenate(parts).astype(np.float32)
            np.save(OUT / f"{name}.npy", E)
            (OUT / f"{name}.json").write_text(json.dumps({"preset": preset, "shape": list(E.shape), "seconds": time.perf_counter() - t0}))
            log.info("%s %s in %.0f s", name, E.shape, time.perf_counter() - t0)
        except Exception:
            log.exception("%s failed", name)
        import keras
        keras.backend.clear_session()
        free_gpu()


if __name__ == "__main__":
    main()
