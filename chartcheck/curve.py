"""Does adding real charts buy performance? One test set for every point, models trained on more and more real charts.

Test: the 510 charts in both tests (track 1's and track 2's) minus near-duplicates of any training chart
(finetune.curve_split). Training, each step containing the one before:
    526     the paper's training charts: the moved charts are just dropped        (track 1 runs)
  1,026     + 500 of the 1,553 charts track 2 moved out of the paper's test       (runpod/run_curve*.sh)
  1,526     + 1,000
  2,077     + all of them: track 2's training charts                              (track 2 runs)
Two recipes: real only, and synthetic → real (the same synthetic-pretrained network, then the real charts).
CNN from scratch, EfficientNetB0, fine-tuned SigLIP, image only, seeds 42 and 7. Paired 95% intervals per seed.

    uv run python -m chartcheck.curve        → reports/curve.{json,md}
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd

from chartcheck.compare_setups import FAIR, FAMILY, SEEDS, source, verdict
from chartcheck.gpu.finetune import curve_split
from chartcheck.ml_logic.data import DATA, ROOT
from chartcheck.ml_logic.metrics import fast, paired_fast

log = logging.getLogger("curve")
POINTS = {526: "t1", 1026: "curve500", 1526: "curve1000", 2077: "t2"}
RECIPES = {"real only": "A", "synthetic → real": "C"}


def preds(fam: str, recipe: str, seed: int, n: int, te: pd.DataFrame) -> np.ndarray | None:
    track = POINTS[n]
    if track in ("t1", "t2"):
        folder, stem = source(fam, "0", seed, RECIPES[recipe])
    else:
        folder, stem = FAIR, (f"curve_{fam}_s{seed}_imagenet" if recipe == "real only" else f"fair_{fam}_ocr0_s{seed}_synth")
    test, rows = folder / f"test_{track}_{stem}.npy", folder / f"rows_{track}_test.npy"
    if not (test.exists() and rows.exists()):
        return None
    pos = pd.Series(np.arange(len(r := np.load(rows))), index=r)
    return np.load(test)[pos.loc[te.index].to_numpy()]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = pd.read_parquet(DATA / "charts.parquet")
    te = curve_split(df, 500)[1]
    P = {(f, r, s, n): p for f in FAMILY for r in RECIPES for s in SEEDS for n in POINTS if (p := preds(f, r, s, n, te)) is not None}
    log.info("%d test charts, %d runs", len(te), len(P))
    out = {"test_charts": len(te), "points": {}, "vs_526": {}, "synthetic_vs_real_only": {}, "website_only": {}}
    for n, track in ((526, "t1"), (2077, "t2")):  # the shortcut bar on the same charts, trained on 526 / 2,077 real charts
        saved = joblib.load(ROOT / "reports" / f"preds_v1_{track}.joblib")
        at = pd.Series(np.arange(len(saved["keys"])), index=saved["keys"])
        e = fast(te, saved["rungs"]["website only (no image)"][0][at.loc[te.key].to_numpy()])
        out["website_only"][n] = {"caught": e["binary"]["recall_at_10pct_false_alarms"], "Hit@2": e["hit_at_2"]}
    md = ["# Does adding real charts buy performance?", "",
          f"The same {len(te)} test charts for every point. 526 = the paper's training charts (the moved charts are just",
          "dropped); then + 500, + 1,000 and + all 1,553 real charts moved out of the paper's test (2,077). Cells: caught at",
          "10% false warnings · Hit@2, mean of seeds 42 and 7 (fewer marked). Changes: paired 95% interval per seed,",
          "✅ / 🔻 only when both seeds agree.", "",
          "| model | recipe | " + " | ".join(f"{n:,} real" for n in POINTS) + " |", "|---|---|" + "---|" * len(POINTS)]
    for f in FAMILY:
        for r in RECIPES:
            cells = []
            for n in POINTS:
                v = [fast(te, P[(f, r, s, n)]) for s in SEEDS if (f, r, s, n) in P]
                if not v:
                    cells.append("training")
                    continue
                c, h = np.mean([e["binary"]["recall_at_10pct_false_alarms"] for e in v]), np.mean([e["hit_at_2"] for e in v])
                out["points"][f"{FAMILY[f]} | {r} | {n}"] = {"caught": float(c), "Hit@2": float(h), "seeds": len(v)}
                cells.append(f"{100 * c:.1f}% · {100 * h:.1f}%" + ("" if len(v) == 2 else " (1 seed)"))
            md.append(f"| {FAMILY[f]} | {r} | " + " | ".join(cells) + " |")

    def change(a_keys, b_keys):
        per = [paired_fast(te, P[a], P[b]) for a, b in zip(a_keys, b_keys) if a in P and b in P]
        if not per:
            return None
        return {k: {"seeds": [p[k] for p in per], "mean_diff": float(np.mean([p[k]["diff"] for p in per])),
                    "verdict": verdict([p[k] for p in per])} for k in ("caught", "Hit@2")}

    cell = lambda c, k: "–" if c is None else f"{100 * c[k]['mean_diff']:+.1f} {c[k]['verdict']}"  # noqa: E731
    md += ["", "Adding real charts (each point vs 526, same model and recipe, in points):", "",
           "| model | recipe | " + " | ".join(f"{n:,}: caught · Hit@2" for n in list(POINTS)[1:]) + " |", "|---|---|" + "---|" * (len(POINTS) - 1)]
    for f in FAMILY:
        for r in RECIPES:
            cs = [change([(f, r, s, n) for s in SEEDS], [(f, r, s, 526) for s in SEEDS]) for n in list(POINTS)[1:]]
            for n, c in zip(list(POINTS)[1:], cs):
                if c:
                    out["vs_526"][f"{FAMILY[f]} | {r} | {n}"] = c
            md.append(f"| {FAMILY[f]} | {r} | " + " | ".join("–" if c is None else f"{cell(c, 'caught')} · {cell(c, 'Hit@2')}" for c in cs) + " |")
    md += ["", "Synthetic pretraining (synthetic → real vs real only, the same real charts, in points):", "",
           "| model | " + " | ".join(f"{n:,}: caught · Hit@2" for n in POINTS) + " |", "|---|" + "---|" * len(POINTS)]
    for f in FAMILY:
        cs = [change([(f, "synthetic → real", s, n) for s in SEEDS], [(f, "real only", s, n) for s in SEEDS]) for n in POINTS]
        for n, c in zip(POINTS, cs):
            if c:
                out["synthetic_vs_real_only"][f"{FAMILY[f]} | {n}"] = c
        md.append(f"| {FAMILY[f]} | " + " | ".join("–" if c is None else f"{cell(c, 'caught')} · {cell(c, 'Hit@2')}" for c in cs) + " |")
    md += ["", "Website only (no image), the shortcut bar on the same charts: " + ", ".join(
        f"trained on {n:,}: {100 * v['caught']:.1f}% · {100 * v['Hit@2']:.1f}%" for n, v in out["website_only"].items()), ""]
    (ROOT / "reports" / "curve.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "reports" / "curve.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
