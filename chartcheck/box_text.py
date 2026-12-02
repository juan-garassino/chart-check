"""The text of every OCR box as a vector, for the layout network (finetune.py OCR=layout).

data/ocr/words.parquet (box_text = the box texts in the row order of boxes.npy) → all-MiniLM-L6-v2 sentence embedding
per unique text (384 numbers) → PCA to 32, fitted on the texts of training charts (track 2's training part, which holds
track 1's training charts too) → data/ocr/layout.npy: (charts, 64, 6 + 32 + 1) = box geometry and value, text vector,
present (1 = a real box, 0 = padding). Rows of data/charts.parquet; synthetic charts are all padding.

    uv run --with sentence-transformers python -m chartcheck.box_text
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from chartcheck.ml_logic.data import DATA

log = logging.getLogger("box_text")
DIMS = 32


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from sentence_transformers import SentenceTransformer
    df = pd.read_parquet(DATA / "charts.parquet").reset_index(drop=True)
    words = pd.read_parquet(DATA / "ocr" / "words.parquet")
    boxes = np.load(DATA / "ocr" / "boxes.npy")
    row = pd.Series(df.index, index=df.key)
    texts = sorted({t for b in words.box_text for t in b})
    log.info("%d charts with OCR, %d unique box texts", len(words), len(texts))
    E = SentenceTransformer("all-MiniLM-L6-v2", device="cpu").encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    train_keys = set(df.key[df.t2.eq("train")])  # never fit on test charts
    fit = sorted({t for k, b in zip(words.key, words.box_text) if k in train_keys for t in b})
    idx = {t: i for i, t in enumerate(texts)}
    pca = PCA(DIMS, random_state=0).fit(E[[idx[t] for t in fit]])
    Z = pca.transform(E).astype(np.float32)
    Z /= Z[[idx[t] for t in fit]].std() + 1e-6
    log.info("PCA %d → %d keeps %.0f%% of the variance", E.shape[1], DIMS, 100 * pca.explained_variance_ratio_.sum())
    T = np.zeros((len(df), boxes.shape[1], DIMS), np.float32)
    for k, b in zip(words.key, words.box_text):
        if len(b):
            T[row[k], :len(b)] = Z[[idx[t] for t in b]]
    L = np.concatenate([boxes[:, :, :-1], T, boxes[:, :, -1:]], axis=2).astype(np.float16)
    assert np.array_equal(L[:, :, -1] > 0, boxes[:, :, -1] > 0)
    np.save(DATA / "ocr" / "layout.npy", L)
    log.info("layout input: %s (geometry 6 + text %d + present 1)", L.shape, DIMS)


if __name__ == "__main__":
    main()
