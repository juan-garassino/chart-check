"""Averaging networks we already trained (no new training): SigLIP seeds and recipes, from the saved test predictions.

    PYTHONPATH=. uv run python -m chartcheck.ensemble   → reports/ensemble.{json,md}
"""
from __future__ import annotations

import json

import pandas as pd

from chartcheck.compare_setups import load, source
from chartcheck.ml_logic.data import DATA, ROOT
from chartcheck.ml_logic.metrics import fast, paired_fast


def main() -> None:
    df = pd.read_parquet(DATA / "charts.parquet")
    out, md = {}, ["# Averaging trained networks (test charts, caught at 10% false warnings · Hit@2)", ""]
    for track in ("t1", "t2"):
        tr, te = df[df[track] == "train"], df[df[track] == "test"]

        def g(fam, setup, s):
            folder, stem = source(fam, "0", s, setup)
            return load(folder, track, stem, df, tr, te)[0]
        A, C, B0 = [g("sig", "A", s) for s in (42, 7)], [g("sig", "C", s) for s in (42, 7)], [g("b0", "A", s) for s in (42, 7)]
        runs = {"SigLIP real only, seed 42": A[0], "SigLIP real only, seed 7": A[1],
                "SigLIP real only, 2 seeds averaged": (A[0] + A[1]) / 2,
                "SigLIP synthetic → real, 2 seeds averaged": (C[0] + C[1]) / 2,
                "SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2)": (A[0] + A[1] + C[0] + C[1]) / 4,
                "SigLIP ×2 + EfficientNetB0 ×2 averaged": (A[0] + A[1] + B0[0] + B0[1]) / 4}
        res = {k: {"caught": fast(te, p)["binary"]["recall_at_10pct_false_alarms"], "Hit@2": fast(te, p)["hit_at_2"]} for k, p in runs.items()}
        four = "SigLIP 4 networks averaged (real only ×2 + synthetic → real ×2)"
        paired = {f"{four} − seed {s}": paired_fast(te, runs[four], single) for s, single in ((42, A[0]), (7, A[1]))}
        out[track] = {"test": res, "paired": paired, "test_charts": len(te)}
        md += [f"## {track} ({len(te):,} test charts)", "", "| networks | caught | Hit@2 |", "|---|---|---|"]
        md += [f"| {k} | {100 * v['caught']:.1f}% | {100 * v['Hit@2']:.1f}% |" for k, v in res.items()]
        md += [""] + [f"- {k}: caught {100 * v['caught']['diff']:+.1f} [{100 * v['caught']['ci95'][0]:+.1f}, {100 * v['caught']['ci95'][1]:+.1f}] · "
                      f"Hit@2 {100 * v['Hit@2']['diff']:+.1f} [{100 * v['Hit@2']['ci95'][0]:+.1f}, {100 * v['Hit@2']['ci95'][1]:+.1f}]"
                      for k, v in paired.items()] + [""]
    (ROOT / "reports" / "ensemble.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "reports" / "ensemble.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
