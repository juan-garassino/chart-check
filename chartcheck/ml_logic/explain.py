"""Templated explanations (no LLM) and Grad-CAM heatmaps from the fine-tuned EfficientNetB0."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from chartcheck.ml_logic.data import SIDE

EXPLAIN = {
    "misleading": "The design may distort how the numbers are read.",
    "misrepresentation": "Sizes or lengths may not match the values they stand for.",
    "3d": "3D effects can make parts look bigger or smaller than they are.",
    "truncated axis": "The axis may not start at zero, which exaggerates differences.",
    "inappropriate use of pie chart": "A pie chart may not fit this data (parts don't add up, or too many slices).",
    "inconsistent tick intervals": "The axis steps may not be evenly spaced.",
    "dual axis": "Two y-axes can suggest a link between series that isn't there.",
    "inconsistent binning size": "Groups or bins may have different widths.",
    "discretized continuous variable": "Continuous data may be cut into classes that change the picture.",
    "inappropriate use of line chart": "A line may connect values that aren't a continuous series.",
    "inappropriate item order": "The order of items may hide or exaggerate a trend.",
    "inverted axis": "An axis may run in the unexpected direction.",
    "inappropriate axis range": "The axis range may squash or stretch the variation.",
}


def prepare(raw: bytes) -> np.ndarray:
    """The same standardisation as training: white square, 448 px, JPEG round trip; then 224 px for the CNN."""
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("P", "LA", "RGBA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        im = bg
    im = im.convert("RGB")
    side = max(im.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    buf = io.BytesIO()
    canvas.resize((SIDE, SIDE), Image.Resampling.LANCZOS).save(buf, format="JPEG", quality=90)
    return np.asarray(Image.open(buf).convert("RGB").resize((224, 224)), dtype=np.float32)


def gradcam(model, x: np.ndarray, target: int) -> np.ndarray:
    """Heatmap (224 x 224, 0..1) of where the CNN looked for output `target`."""
    import tensorflow as tf
    layers = {type(l).__name__: l for l in model.layers}
    conv = next(l for n, l in layers.items() if "ImageConverter" in n)
    backbone = next(l for n, l in layers.items() if "Backbone" in n)
    gap = next(l for l in model.layers if "GlobalAveragePooling" in type(l).__name__)
    head = model.get_layer("heads")
    with tf.GradientTape() as tape:
        fmap = backbone(conv(x[None]))
        tape.watch(fmap)
        score = head(gap(fmap))[:, target]
    g = tape.gradient(score, fmap)
    w = tf.reduce_mean(g, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(fmap * w[:, None, None, :], axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-9)
    return np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR)) / 255.0


def overlay(x: np.ndarray, cam: np.ndarray) -> bytes:
    heat = np.stack([cam, 0.2 * cam, 1 - cam], -1) * 255
    mix = (0.6 * x + 0.4 * heat).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(mix).save(buf, format="PNG")
    return buf.getvalue()
