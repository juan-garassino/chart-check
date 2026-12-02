"""Like for like: every model, the same data. Three recipes (runpod/run_setups*.sh), scored on the same real test charts.

  real only          the track's real training charts (526 / 2,077)
  synthetic only     the same 11,997 synthetic training charts for every model, no real chart (the paper's protocol)
  synthetic → real   the synthetic-only network, then trained further on the real training charts

Pixels only. Main models: CNN from scratch, EfficientNetB0 (± OCR boxes with text and attention), fine-tuned SigLIP
(± the same OCR), seeds 42 and 7. Baselines: the dummy (label rates) and the website alone (no image), the dataset's
shortcut. A difference counts only when the paired 95% interval (300 resamples of near-duplicate groups) is on the same
side of 0 for BOTH seeds: one seed alone moved "caught" by 5 points. Caught at 10% false warnings and Hit@2 need no
threshold from training, so "synthetic only" gets no help from real charts. The 12 OCR rule features and the plain OCR
box set are in the appendix (reports/setups.json): no effect, dropped.

    uv run python -m chartcheck.compare_setups        → reports/setups.{json,md}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from chartcheck.ml_logic.data import DATA, ROOT
from chartcheck.ml_logic.metrics import evaluate, paired_fast, thresholds

log = logging.getLogger("compare_setups")
FAIR, OCRD, NEXT = DATA / "ft_fair", DATA / "ft_ocr", DATA / "ft_next"
FAMILY = {"cnn": "CNN from scratch", "b0": "EfficientNetB0", "sig": "SigLIP"}
MODE = {"0": "", "1": " + 12 OCR rule features", "boxes": " + OCR box set", "layout": " + OCR text (attention)"}
MAIN = [("cnn", "0"), ("b0", "0"), ("b0", "layout"), ("sig", "0"), ("sig", "layout")]
APPENDIX = [("b0", "1"), ("b0", "boxes"), ("sig", "1"), ("sig", "boxes")]
SETUP = {"A": "real only", "B": "synthetic only", "C": "synthetic → real"}
SEEDS = (42, 7)
ISSUES = ["truncated axis", "inconsistent tick intervals", "inverted axis", "inappropriate item order", "3d", "misrepresentation"]
BASELINES = {"dummy": "E0 dummy (label rates)", "website only": "website only (no image)"}


def name(fam: str, mode: str) -> str:
    return FAMILY[fam] + MODE[mode]


def source(fam: str, mode: str, seed: int, setup: str) -> tuple[Path, str]:
    """Where a run's predictions are: real only reuses the earlier runs of the same script and settings."""
    if setup == "A":
        if fam == "cnn":
            return FAIR, f"fair_cnn_ocr0_s{seed}_imagenet"
        if fam == "b0":
            return OCRD, f"ocr{mode}_s{seed}_imagenet"
        if seed == 42:
            return (NEXT, "siglip_imagenet") if mode == "0" else (OCRD, f"ocr{mode}_siglip_imagenet")
        return FAIR, f"fair_sig_ocr{mode}_s{seed}_imagenet"
    return FAIR, f"fair_{fam}_ocr{mode}_s{seed}_" + ("synthonly" if setup == "B" else "synth")


def load(folder: Path, track: str, stem: str, df: pd.DataFrame, tr: pd.DataFrame, te: pd.DataFrame):
    """Test predictions in te's order + thresholds (real only, synthetic → real: out-of-fold on the real training
    charts; synthetic only: synthetic validation charts). The thresholds only matter for F1, not caught / Hit@2."""
    test, oof = folder / f"test_{track}_{stem}.npy", folder / f"oof_{track}_{stem}.npy"
    if not (test.exists() and oof.exists()):
        return None
    pos = lambda f: pd.Series(np.arange(len(r := np.load(folder / f))), index=r)  # noqa: E731
    t = np.load(test)[pos(f"rows_{track}_test.npy").loc[te.index].to_numpy()]
    if stem.endswith("synthonly"):
        sv = np.load(folder / "rows_synthval.npy")
        return t, thresholds(df.loc[sv], np.load(folder / f"synthval_{stem}.npy"))
    return t, thresholds(tr, np.load(oof)[pos(f"rows_{track}_train.npy").loc[tr.index].to_numpy()])


def verdict(cs: list[dict]) -> str:
    if len(cs) == 1:
        c = cs[0]
        return ("✅" if c["beats"] else "🔻" if c["ci95"][1] < 0 else "➖") + " (1 seed)"
    if all(c["beats"] for c in cs):
        return "✅"
    return "🔻" if all(c["ci95"][1] < 0 for c in cs) else "➖"


def compare(te, a_runs: list, b_runs: list) -> dict | None:
    """a vs b per seed (b_runs may be one baseline used for every seed); both metrics, verdict over the seeds."""
    b_runs = b_runs * len(a_runs) if len(b_runs) == 1 else b_runs
    pairs = [(a, b) for a, b in zip(a_runs, b_runs) if a is not None and b is not None]
    if not pairs:
        return None
    per = [paired_fast(te, a, b) for a, b in pairs]
    return {k: {"seeds": [p[k] for p in per], "mean_diff": float(np.mean([p[k]["diff"] for p in per])),
                "verdict": verdict([p[k] for p in per])} for k in ("caught", "Hit@2")}


def cell(c: dict | None, k: str) -> str:
    return "–" if c is None else f"{100 * c[k]['mean_diff']:+.1f} {c[k]['verdict']}"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = pd.read_parquet(DATA / "charts.parquet")
    out = {}
    md = ["# Like for like: every model, the same data (pixels only)", "",
          "Test charts only. Cells: **caught** at 10% false warnings · **Hit@2** (one of the 2 named issues is right),",
          "mean of seeds 42 and 7 (fewer seeds are marked). Changes: paired 95% interval per seed; ✅ / 🔻 only when both",
          "seeds agree, ➖ otherwise. Recipes: real only · synthetic only (11,997 synthetic charts, no real one) · synthetic → real.", ""]
    for track in ("t1", "t2"):
        tr, te = df[df[track].eq("train")], df[df[track].eq("test")]
        saved = joblib.load(ROOT / "reports" / f"preds_v1_{track}.joblib")
        at = pd.Series(np.arange(len(saved["keys"])), index=saved["keys"])
        base = {k: saved["rungs"][r][0][at.loc[te.key].to_numpy()] for k, r in BASELINES.items()}
        runs, res = {}, {"test": {}, "vs_baselines": {}, "changes": {}, "per_issue": {}, "appendix": {}}
        for fam, mode in MAIN + APPENDIX:
            for setup in SETUP:
                for seed in SEEDS:
                    folder, stem = source(fam, mode, seed, setup)
                    if (r := load(folder, track, stem, df, tr, te)) is not None:
                        runs[(fam, mode, setup, seed)] = r[0]
                        ev = evaluate(te, *r)
                        key = "appendix" if (fam, mode) in APPENDIX else "test"
                        res[key][f"{name(fam, mode)} | {SETUP[setup]} | seed {seed}"] = {
                            "caught": ev["binary"]["recall_at_10pct_false_alarms"], "Hit@2": ev["hit_at_2"], "roc": ev["binary"]["roc_auc"],
                            **{f"pr_auc {i}": ev["labels"][i]["pr_auc"] for i in ISSUES}}
        log.info("%s: %d runs", track, len(runs))
        get = lambda fam, mode, setup: [runs.get((fam, mode, setup, s)) for s in SEEDS]  # noqa: E731

        def mean(fam, mode, setup, k):
            v = [res["test"][f"{name(fam, mode)} | {SETUP[setup]} | seed {s}"][k] for s in SEEDS if (fam, mode, setup, s) in runs]
            return (float(np.mean(v)), len(v)) if v else (None, 0)

        md += [f"## Track {track[1]} ({len(tr):,} real training / {len(te):,} test charts)", "",
               "| model | " + " | ".join(SETUP.values()) + " |", "|---|---|---|---|"]
        for short in BASELINES:
            ev = evaluate(te, base[short], saved["rungs"][BASELINES[short]][1])
            res["test"][f"baseline: {short}"] = {"caught": ev["binary"]["recall_at_10pct_false_alarms"], "Hit@2": ev["hit_at_2"]}
            md.append(f"| baseline: {short} | {100 * ev['binary']['recall_at_10pct_false_alarms']:.1f}% · {100 * ev['hit_at_2']:.1f}% | | |")
        for fam, mode in MAIN:
            cells = []
            for setup in SETUP:
                (c, n), (h, _) = mean(fam, mode, setup, "caught"), mean(fam, mode, setup, "Hit@2")
                cells.append("training" if c is None else f"{100 * c:.1f}% · {100 * h:.1f}%" + ("" if n == 2 else " (1 seed)"))
            md.append(f"| {name(fam, mode)} | " + " | ".join(cells) + " |")

        md += ["", "Against the baselines (difference in points):", "",
               "| model | recipe | vs website: caught | vs website: Hit@2 | vs dummy: Hit@2 |", "|---|---|---|---|---|"]
        for fam, mode in MAIN:
            for setup in SETUP:
                w, d = compare(te, get(fam, mode, setup), [base["website only"]]), compare(te, get(fam, mode, setup), [base["dummy"]])
                if w:
                    res["vs_baselines"][f"{name(fam, mode)} | {SETUP[setup]}"] = {"website only": w, "dummy": d}
                    md.append(f"| {name(fam, mode)} | {SETUP[setup]} | {cell(w, 'caught')} | {cell(w, 'Hit@2')} | {cell(d, 'Hit@2')} |")

        changes = []
        for fam, mode in MAIN:
            changes += [((fam, mode, s), (fam, mode, "A"), f"{name(fam, mode)}: {SETUP[s]} vs real only") for s in ("B", "C")]
        for fam in ("b0", "sig"):
            changes += [((fam, "layout", s), (fam, "0", s), f"{FAMILY[fam]}: + OCR text vs image only ({SETUP[s]})") for s in SETUP]
        changes += [(("b0", "0", s), ("cnn", "0", s), f"EfficientNetB0 vs CNN from scratch ({SETUP[s]})") for s in SETUP]
        changes += [(("sig", "0", s), ("b0", "0", s), f"SigLIP vs EfficientNetB0 ({SETUP[s]})") for s in SETUP]
        md += ["", "Changes (paired, difference in points):", "", "| change | caught | Hit@2 |", "|---|---|---|"]
        for a, b, label in changes:
            if (c := compare(te, get(*a), get(*b))) is not None:
                res["changes"][label] = c
                md.append(f"| {label} | {cell(c, 'caught')} | {cell(c, 'Hit@2')} |")

        md += ["", "Per issue (PR-AUC, mean of seeds):", "", "| model | recipe | " + " | ".join(ISSUES) + " |", "|---" * (2 + len(ISSUES)) + "|"]
        for fam, mode in MAIN:
            for setup in ("A", "C"):
                vals = [mean(fam, mode, setup, f"pr_auc {i}")[0] for i in ISSUES]
                if vals[0] is not None:
                    res["per_issue"][f"{name(fam, mode)} | {SETUP[setup]}"] = dict(zip(ISSUES, vals))
                    md.append(f"| {name(fam, mode)} | {SETUP[setup]} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")

        # the earlier ladder (frozen embeddings, CNNs, stacks; one run each, real charts) against the same bars
        md += ["", "The earlier ladder (reports/ladder_v1.json, one run each) against the baselines:", "",
               "| rung | caught | vs website: caught | Hit@2 | vs website: Hit@2 | vs dummy: Hit@2 |", "|---|---|---|---|---|---|"]
        res["ladder_vs_baselines"] = {}
        for rung, (P, th) in saved["rungs"].items():
            if rung in BASELINES.values():
                continue
            p = P[at.loc[te.key].to_numpy()]
            ev = evaluate(te, p, th)
            w, d = compare(te, [p], [base["website only"]]), compare(te, [p], [base["dummy"]])
            res["ladder_vs_baselines"][rung] = {"caught": ev["binary"]["recall_at_10pct_false_alarms"], "Hit@2": ev["hit_at_2"], "website only": w, "dummy": d}
            md.append(f"| {rung} | {100 * ev['binary']['recall_at_10pct_false_alarms']:.1f}% | {cell(w, 'caught')} | "
                      f"{100 * ev['hit_at_2']:.1f}% | {cell(w, 'Hit@2')} | {cell(d, 'Hit@2')} |")
        md.append("")
        out[track] = res
    (ROOT / "reports" / "setups.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "reports" / "setups.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
