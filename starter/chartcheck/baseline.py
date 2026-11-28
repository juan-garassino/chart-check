"""Day 1: the dummy baseline on your split, with the metrics you'll report all week.

    uv run python -m chartcheck.baseline
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chartcheck.ml_logic.data import DATA
from chartcheck.ml_logic.metrics import TARGETS, evaluate, thresholds


def main() -> None:
    df = pd.read_parquet(DATA / "charts.parquet")
    for track in ("t1", "t2"):
        tr, te = df[df[track].eq("train")], df[df[track].eq("test")]
        prior = tr[TARGETS].mean().to_numpy()
        noise = np.random.default_rng(0).normal(0, 1e-6, (len(tr), len(TARGETS)))
        th = thresholds(tr, np.tile(prior, (len(tr), 1)) + noise)
        ev = evaluate(te, np.tile(prior, (len(te), 1)), th)  # the test: only for the dummy, never for your choices
        print(track, "dummy:", {"recall_at_10pct_false_alarms": round(ev["binary"]["recall_at_10pct_false_alarms"], 3),
                                "hit_at_2": round(ev["hit_at_2"], 3), "binary_macro_f1": round(ev["binary"]["macro_f1"], 3)})


if __name__ == "__main__":
    main()
