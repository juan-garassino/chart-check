"""Fewer issue labels: is a model trained on fewer issues better than the 12-issue model on the SAME issues?

Fair comparison: the 12-issue model's predictions are cut to the kept issues (scoring on fewer issues alone makes
Hit@2 easier for every model, the dummy too), then paired with the fewer-issue model on the same test charts.
"misleading" is always "has any of the 12 issues" (labels dropped, never charts).

    DROP_LABELS="…" RUN_TAG=drop3 uv run python -m chartcheck.compare_drop   → reports/drop_labels_drop3.{json,md}
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd

from chartcheck.ml_logic.data import ALL_LABELS, DATA, LABELS, ROOT
from chartcheck.ml_logic.metrics import COMPARE, TARGETS, evaluate, paired_diff_ci

ROWS = ["E1 real only: effb0", "E1 real only: siglip_so400m + clip_l336", "E8 fine-tuned EfficientNetB0, ImageNet start",
        "E8 fine-tuned EfficientNetB0, synthetic pretraining", "E8 fine-tuned small CNN from scratch, real charts only",
        "E8 fine-tuned small CNN from scratch, synthetic pretraining", "E15 stacked: E14b | E8", "E19 stacked with the LLM: E14b | E8 | E17 | E18"]
SHORT = {"recall_at_10pct_false_alarms": "caught", "hit_at_2": "Hit@2"}


def mark(c: dict) -> str:
    return "✅" if c["beats"] else ("🔻" if c["ci95"][1] < 0 else "➖")


def main() -> None:
    tag = os.environ["RUN_TAG"]
    df = pd.read_parquet(DATA / "charts.parquet").set_index("key", drop=False)
    keep = [0] + [1 + ALL_LABELS.index(lab) for lab in LABELS]
    out = {"run_tag": tag, "dropped": [lab for lab in ALL_LABELS if lab not in LABELS], "kept": LABELS, "tracks": {}}
    md = [f"# {len(LABELS)} issues instead of 12 ({tag})", "", f"Dropped: {', '.join(out['dropped'])}.", "",
          "12-issue model scored on the kept issues → model trained on the kept issues, same test charts, paired 95% interval",
          "of the difference (300 resamples). ✅ above 0, 🔻 below 0, ➖ within noise.", ""]
    for tr in ("t1", "t2"):
        a, b = joblib.load(ROOT / "reports" / f"preds_v1_{tr}.joblib"), joblib.load(ROOT / "reports" / f"preds_v1_{tag}_{tr}.joblib")
        assert (a["keys"] == b["keys"]).all(), "different test charts"
        Y = df.loc[a["keys"]].reset_index(drop=True)
        res = {"misleading_test_charts_without_kept_issue": int(((Y.misleading == 1) & ~Y[LABELS].any(axis=1)).sum()), "rows": {}}
        md += [f"## Track {tr[1]}", "", "| model | caught at 10% false warnings | Hit@2 |", "|---|---|---|"]
        for name in ROWS:
            role = name.split(":")[0] if name.startswith(("E15 ", "E19 ")) else name  # stacks: same role, members may differ
            na = next((n for n in a["rungs"] if n == name or (role != name and n.startswith(role + ":"))), None)
            nb = next((n for n in b["rungs"] if n == name or (role != name and n.startswith(role + ":"))), None)
            if na is None or nb is None:
                continue
            Pa, tha = a["rungs"][na]
            Pb, thb = b["rungs"][nb]
            name = na if na == nb else f"{na} → {nb.split(': ', 1)[1]}"
            Pa, tha = Pa[:, keep], {t: tha[t] for t in TARGETS}
            ea, eb = evaluate(Y, Pa, tha), evaluate(Y, Pb, thb)
            ci = {k: paired_diff_ci(Y, Pb, thb, Pa, tha, COMPARE[k]) for k in SHORT}
            res["rows"][name] = {SHORT[k]: {"twelve": (ea["binary"]["recall_at_10pct_false_alarms"] if k.startswith("recall") else ea["hit_at_2"]),
                                            "fewer": (eb["binary"]["recall_at_10pct_false_alarms"] if k.startswith("recall") else eb["hit_at_2"]),
                                            **ci[k]} for k in SHORT}
            cell = lambda s: f"{100 * res['rows'][name][s]['twelve']:.0f}% → {100 * res['rows'][name][s]['fewer']:.0f}% {mark(res['rows'][name][s])}"  # noqa: E731
            md.append(f"| {name} | {cell('caught')} | {cell('Hit@2')} |")
        md += ["", f"Misleading test charts with only dropped issues (left out of Hit@2): {res['misleading_test_charts_without_kept_issue']}.", ""]
        out["tracks"][tr] = res
    (ROOT / "reports" / f"drop_labels_{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "reports" / f"drop_labels_{tag}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
