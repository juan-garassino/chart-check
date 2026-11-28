"""Zoomed views for the GPU: each real chart cut at full resolution into 4 overlapping quadrants (the bottom-left one holds
the axis origin and the tick labels), each padded to a square and saved at 384 px → data/crops/<key>_q<i>.jpg.
The frozen embedding of a quarter of the chart sees text ~2x larger than the embedding of the whole chart.

    uv run python -m chartcheck.crops && tar cf crops.tar data/crops   # then embed with CROPS=1 on RunPod
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image

from chartcheck.ml_logic.data import DATA

SIZE, OVERLAP = 384, 0.1


def cut(key: str) -> None:
    im = Image.open(DATA / "raw" / "real" / f"{key[1:]}.png").convert("RGB")
    W, H = im.size
    for q, (x, y) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        x0, y0 = max(0, (x * 0.5 - OVERLAP * x) * W), max(0, (y * 0.5 - OVERLAP * y) * H)
        part = im.crop((int(x0), int(y0), int(min(W, x0 + (0.5 + OVERLAP) * W)), int(min(H, y0 + (0.5 + OVERLAP) * H))))
        side = max(part.size)
        sq = Image.new("RGB", (side, side), (255, 255, 255))
        sq.paste(part, ((side - part.width) // 2, (side - part.height) // 2))
        sq.resize((SIZE, SIZE), Image.LANCZOS).save(DATA / "crops" / f"{key}_q{q}.jpg", quality=90)


def main() -> None:
    (DATA / "crops").mkdir(exist_ok=True)
    keys = pd.read_parquet(DATA / "charts.parquet").query("source == 'real'").key.tolist()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(cut, keys, chunksize=32))
    print(len(keys), "charts cut into 4 views")


if __name__ == "__main__":
    main()
