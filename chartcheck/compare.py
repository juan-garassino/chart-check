"""Data versions compared on the same test charts with the original labels: v1 (as published), v2 (hand + agent
curation), v3 (v2 + Sonnet's review of Haiku-vs-label disagreements). Paired bootstrap per rung, version minus v1.

Needs reports/preds_<version>_<track>.joblib from `DATA_VERSION=<v> python -m chartcheck.ladder`.
Writes reports/versions.json and prints one markdown table per track.

    uv run python -m chartcheck.compare
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from chartcheck.ml_logic.data import DATA, ROOT
from chartcheck.ml_logic.metrics import COMPARE, fast, paired_diff_ci

VERSIONS = ["v1", "v2", "v3"]
SHOW = ["recall_at_10pct_false_alarms", "hit_at_2", "binary_roc_auc", "reddit_roc_auc"]


def main() -> None:
    charts = pd.read_parquet(DATA / "charts.parquet").set_index("key")
    out = {}
    for track in ("t1", "t2"):
        runs = {v: joblib.load(f) for v in VERSIONS if (f := ROOT / "reports" / f"preds_{v}_{track}.joblib").exists()}
        if "v1" not in runs:
            print(f"{track}: no v1 predictions yet")
            continue
        keys = runs["v1"]["keys"]
        Y = charts.loc[keys].reset_index()  # original labels for every version
        rungs = [r for r in runs["v1"]["rungs"] if all(r in x["rungs"] for x in runs.values())]
        out[track] = {}
        print(f"\n### {track}: {len(Y)} test charts, versions {list(runs)}\n")
        print("| rung | " + " | ".join(f"{v} {m}" for v in runs for m in ("recall@10%FA", "hit@2")) + " | v2−v1 recall | v3−v1 recall |")
        print("|---" * (1 + 2 * len(runs) + 2) + "|")
        for r in rungs:
            row = {}
            for v, x in runs.items():
                assert (x["keys"] == keys).all(), "test charts differ between versions"
                row[v] = {m: COMPARE[m](fast(Y, x["rungs"][r][0])) for m in SHOW}
            diffs = {}
            for v in runs:
                if v == "v1":
                    continue
                A, ta = runs[v]["rungs"][r]
                B, tb = runs["v1"]["rungs"][r]
                diffs[f"{v} - v1"] = {m: paired_diff_ci(Y, A, ta, B, tb, COMPARE[m]) for m in SHOW}
            out[track][r] = {"scores": row, "paired": diffs}
            fmt = lambda d: f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else ""  # noqa: E731
            cells = [f"{row[v][m]:.3f}" for v in runs for m in ("recall_at_10pct_false_alarms", "hit_at_2")]
            cells += [fmt(diffs.get(f"{v} - v1", {}).get("recall_at_10pct_false_alarms")) for v in ("v2", "v3")]
            print(f"| {r} | " + " | ".join(cells) + " |")
    (ROOT / "reports" / "versions.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
