"""Your models. Keras (KerasHub presets download without a login). Use a Colab GPU for anything beyond EfficientNetB0.

    import keras_hub
    conv = keras_hub.layers.ImageConverter.from_preset("efficientnet_b0_ra_imagenet")   # resize + normalise
    backbone = keras_hub.models.Backbone.from_preset("efficientnet_b0_ra_imagenet")      # (N, 7, 7, 1280) feature map
    clip = keras_hub.models.Backbone.from_preset("clip_vit_base_patch32")                # clip.get_vision_embeddings(conv(x)) → (N, 512)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def embed(paths: list[str], preset: str) -> np.ndarray:
    """TODO day 2: one vector per chart from a frozen encoder (pad to square, never crop: the axes matter)."""
    raise NotImplementedError


def fit_heads(X: np.ndarray, Y: pd.DataFrame):
    """TODO day 2-3: one logistic regression per target ("misleading" + 12 labels); grouped CV with the folds in charts.parquet."""
    raise NotImplementedError


def finetune(train: pd.DataFrame):
    """TODO day 3-4: EfficientNetB0 + sigmoid heads, binary cross-entropy. Try synthetic pretraining first."""
    raise NotImplementedError
