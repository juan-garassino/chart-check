"""Metrics: the slides' (macro-F1, per-label precision/recall, clean-chart warning rate) and the paper's (binary accuracy and
macro-F1, exact match on misleading charts)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from chartcheck.ml_logic.data import FOCUS, LABELS

TARGETS = ["misleading", *LABELS]


def best_threshold(y: np.ndarray, p: np.ndarray, macro: bool = False) -> float:
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    f = (lambda t: f1_score(y, p >= t, average="macro")) if macro else (lambda t: f1_score(y, p >= t, zero_division=0))
    return float(max(grid, key=f))


def thresholds(Y: pd.DataFrame, P: np.ndarray) -> dict:
    return {t: best_threshold(Y[t].to_numpy(), P[:, j], macro=(t == "misleading")) for j, t in enumerate(TARGETS)}


def evaluate(Y: pd.DataFrame, P: np.ndarray, th: dict) -> dict:
    """Y: the charts (targets, site, chart type). P: probabilities in TARGETS order."""
    out, y, p = {}, Y["misleading"].to_numpy(), P[:, 0]
    flag = p >= th["misleading"]
    out["binary"] = {"accuracy": float(accuracy_score(y, flag)), "macro_f1": float(f1_score(y, flag, average="macro")),
                     "precision": float(precision_score(y, flag, zero_division=0)), "recall": float(recall_score(y, flag)),
                     "roc_auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None}
    out["binary"]["recall_at_10pct_false_alarms"] = recall_at_fpr(y, p, 0.10)
    out["binary"]["threshold_at_10pct_false_alarms"] = threshold_at_fpr(y, p, 0.10)
    per, F = {}, np.zeros((len(Y), len(LABELS)), bool)
    for j, lab in enumerate(LABELS, 1):
        yl, pl = Y[lab].to_numpy(), P[:, j]
        F[:, j - 1] = pl >= th[lab]
        per[lab] = {"support": int(yl.sum()), "pr_auc": float(average_precision_score(yl, pl)) if yl.sum() else None,
                    "base_rate": float(yl.mean()), "precision": float(precision_score(yl, F[:, j - 1], zero_division=0)),
                    "recall": float(recall_score(yl, F[:, j - 1], zero_division=0)), "f1": float(f1_score(yl, F[:, j - 1], zero_division=0))}
    out["labels"] = per
    out["macro_f1_12"] = float(np.mean([v["f1"] for v in per.values()]))
    out["macro_f1_focus"] = float(np.mean([per[k]["f1"] for k in FOCUS]))
    out["macro_pr_auc_focus"] = float(np.mean([per[k]["pr_auc"] for k in FOCUS]))
    clean = y == 0
    out["clean_charts_warned"] = float(F[clean].any(1).mean()) if clean.any() else None
    true = Y[LABELS].to_numpy().astype(bool)
    mis = (y == 1) & true.any(1)  # misleading charts with at least one kept issue (all of them with 12 labels)
    out["misleading_without_kept_issue"] = int(((y == 1) & ~true.any(1)).sum())
    L = P[:, 1:]
    top2 = np.argsort(-L, axis=1)[:, :2]
    out["hit_at_1"] = float(np.mean([true[i, top2[i, 0]] for i in np.flatnonzero(mis)]))
    out["hit_at_2"] = float(np.mean([true[i, top2[i]].any() for i in np.flatnonzero(mis)]))
    out["exact_match"] = float((F[mis] == true[mis]).all(1).mean())
    out["partial_match"] = float(((F[mis] <= true[mis]).all(1) & F[mis].any(1)).mean())  # a non-empty subset of the truth
    inside = {}
    for site, name in (("i.redd.it", "reddit"), ("i.imgur.com", "imgur")):
        m = (Y.site == site).to_numpy()
        if m.sum() > 10 and 0 < y[m].mean() < 1:
            inside[name] = {"charts": int(m.sum()), "roc_auc": float(roc_auc_score(y[m], p[m]))}
    out["inside_website"] = inside
    by_type = {}
    first = Y.chart_type.map(lambda c: c[0] if len(c) else "none")
    for ct in ("bar chart", "pie chart", "line chart", "other"):
        m = (first == ct).to_numpy()
        if m.sum() > 20 and 0 < y[m].mean() < 1:
            by_type[ct] = {"charts": int(m.sum()), "roc_auc": float(roc_auc_score(y[m], p[m]))}
    out["by_chart_type"] = by_type
    return out


def threshold_at_fpr(y: np.ndarray, p: np.ndarray, fpr: float) -> float:
    """The lowest threshold that warns on at most `fpr` of the clean charts."""
    clean = np.sort(p[y == 0])
    return float(clean[min(len(clean) - 1, int(np.ceil((1 - fpr) * len(clean))))]) if len(clean) else 0.5


def recall_at_fpr(y: np.ndarray, p: np.ndarray, fpr: float) -> float:
    """Share of misleading charts caught when at most `fpr` of clean charts get a warning."""
    return float((p[y == 1] > threshold_at_fpr(y, p, fpr)).mean()) if (y == 1).any() else 0.0


def selection_score(ev: dict) -> float:
    """What the ladder maximises (the user's view): catch misleading charts without crying wolf, and name the issue."""
    return 0.5 * ev["binary"]["recall_at_10pct_false_alarms"] + 0.5 * ev["hit_at_2"]


def bootstrap_ci(Y: pd.DataFrame, P: np.ndarray, th: dict, fn, n: int = 300, seed: int = 42) -> list[float]:
    """95% interval of fn(fast(...)), resampling near-duplicate groups."""
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(range(len(Y))).groupby(Y.group.to_numpy()).indices.values())
    vals = []
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        try:
            vals.append(fn(fast(Y.iloc[i], P[i])))
        except (ValueError, TypeError, KeyError):
            continue
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def fast(Y: pd.DataFrame, P: np.ndarray) -> dict:
    """Only what the baseline comparisons need, without the full report (called thousands of times)."""
    y = Y["misleading"].to_numpy()
    p = P[:, 0]
    true = Y[LABELS].to_numpy().astype(bool)
    mis = np.flatnonzero((y == 1) & true.any(1))
    top2 = np.argsort(-P[mis, 1:], axis=1)[:, :2]
    out = {"binary": {"recall_at_10pct_false_alarms": recall_at_fpr(y, p, 0.10),
                      "roc_auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None},
           "hit_at_2": float(np.take_along_axis(true[mis], top2, axis=1).any(1).mean()) if len(mis) else None,
           "inside_website": {}, "labels": {}}
    m = (Y.site == "i.redd.it").to_numpy()
    if m.sum() > 10 and 0 < y[m].mean() < 1:
        out["inside_website"]["reddit"] = {"roc_auc": float(roc_auc_score(y[m], p[m]))}
    for lab in FOCUS:
        j = 1 + LABELS.index(lab)
        yl = true[:, j - 1]
        out["labels"][lab] = {"pr_auc": float(average_precision_score(yl, P[:, j])) if yl.any() else None}
    return out


def paired_diff_ci(Y: pd.DataFrame, A: np.ndarray, th_a: dict, B: np.ndarray, th_b: dict, fn, n: int = 300, seed: int = 42) -> dict:
    """fn(model) - fn(baseline) on the same resampled charts (near-duplicate groups kept together): mean and 95% interval.
    "beats" is true when the whole interval is above zero."""
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(range(len(Y))).groupby(Y.group.to_numpy()).indices.values())
    vals = []
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        try:
            vals.append(fn(fast(Y.iloc[i], A[i])) - fn(fast(Y.iloc[i], B[i])))
        except (ValueError, TypeError, KeyError):
            continue
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"diff": float(np.mean(vals)), "ci95": [float(lo), float(hi)], "beats": bool(lo > 0)}


def paired_fast(Y: pd.DataFrame, A: np.ndarray, B: np.ndarray, n: int = 300, seed: int = 42) -> dict:
    """Caught at 10% false warnings and Hit@2, model A minus model B, on the same resampled charts (near-duplicate
    groups kept together): the same resamples and numbers as paired_diff_ci for these two metrics, in one pass."""
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(range(len(Y))).groupby(Y.group.to_numpy()).indices.values())
    y, true = Y["misleading"].to_numpy(), Y[LABELS].to_numpy().astype(bool)
    mis = (y == 1) & true.any(1)

    def hits(P):
        return np.take_along_axis(true, np.argsort(-P[:, 1:], axis=1)[:, :2], axis=1).any(1)
    ha, hb, vals = hits(A), hits(B), {"caught": [], "Hit@2": []}
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        yi, mi = y[i], mis[i]
        vals["caught"].append(recall_at_fpr(yi, A[i, 0], 0.10) - recall_at_fpr(yi, B[i, 0], 0.10))
        vals["Hit@2"].append(ha[i][mi].mean() - hb[i][mi].mean())
    out = {}
    for k, v in vals.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[k] = {"diff": float(np.mean(v)), "ci95": [float(lo), float(hi)], "beats": bool(lo > 0)}
    return out


COMPARE = {  # what "above the baseline" is checked on
    "recall_at_10pct_false_alarms": lambda e: e["binary"]["recall_at_10pct_false_alarms"],
    "hit_at_2": lambda e: e["hit_at_2"],
    "binary_roc_auc": lambda e: e["binary"]["roc_auc"],
    "reddit_roc_auc": lambda e: e["inside_website"]["reddit"]["roc_auc"],
    **{f"pr_auc {lab}": (lambda e, lab=lab: e["labels"][lab]["pr_auc"]) for lab in FOCUS},
}
