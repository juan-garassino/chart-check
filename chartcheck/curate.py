"""Build the second dataset, v2 = v1 + AI-assisted curation. v1 (data/charts.parquet) is never modified.

data/charts_v2.parquet adds, per chart:
  <target>__c   curated targets (reviews in data/curation/review_*.csv applied: relabel / add)
  broken        not a chart at all (data/curation/broken.csv), left out of TRAINING in v2
  reviewed_by   which review file looked at it, and its decision
Training on v2 uses the curated targets; evaluation always uses the original labels on the same test charts, so v1 and
v2 models are compared on identical data.

    uv run python -m chartcheck.curate               # v2
    uv run python -m chartcheck.curate --version v3  # v3 = v2 + data/curation_v3/
"""
from __future__ import annotations

import argparse

import pandas as pd

from chartcheck.ml_logic.data import DATA
from chartcheck.ml_logic.data import ALL_LABELS as LABELS
from chartcheck.ml_logic.metrics import TARGETS


# which review folders make each dataset version: v3 = v2 + the LLM adjudication of Haiku-vs-label disagreements
SOURCES = {"v2": ["curation"], "v3": ["curation", "curation_v3"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="v2", choices=sorted(SOURCES))
    version = ap.parse_args().version
    df = pd.read_parquet(DATA / "charts.parquet")
    for t in TARGETS:
        df[f"{t}__c"] = df[t]
    df["reviewed_by"], df["decision"] = "", ""
    broken = set(pd.read_csv(DATA / "curation" / "broken.csv").key)
    files = [f for d in SOURCES[version] for f in sorted((DATA / d).glob("review_*.csv"))]
    for f in files:
        for r in pd.read_csv(f).itertuples():
            m = df.key.eq(r.key)
            df.loc[m, "reviewed_by"], df.loc[m, "decision"] = f.stem, r.decision
            if r.decision == "not_a_chart":
                broken.add(r.key)
            if r.decision not in ("relabel", "add"):
                continue
            new = [x for x in str(r.new_labels).split(";") if x and x != "nan"]
            for lab in LABELS:
                old = int(df.loc[m, f"{lab}__c"].iloc[0])
                df.loc[m, f"{lab}__c"] = int(lab in new) if r.decision == "relabel" else max(old, int(lab in new))
            df.loc[m, "misleading__c"] = int(df.loc[m, [f"{lab}__c" for lab in LABELS]].to_numpy().any())
    df["broken"] = df.key.isin(broken)
    df.to_parquet(DATA / f"charts_{version}.parquet")
    changed = (df[[f"{t}__c" for t in TARGETS]].to_numpy() != df[TARGETS].to_numpy()).any(1)
    print(f"reviewed {int((df.reviewed_by != '').sum())} charts, labels changed on {int(changed.sum())}, broken {len(broken)}")
    print(df[changed][["key", "official", "t1", "t2", "reviewed_by"]].to_string(index=False))


if __name__ == "__main__":
    main()
