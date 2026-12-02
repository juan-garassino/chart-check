"""The experiment ladder on the embedding bank: every step judged by grouped 5-fold CV on real charts, then each track's
chosen model is scored once on its test charts.

    uv run python -m chartcheck.ladder            # reads data/emb/*.npy (+ data/ft/*.npy), writes reports/ladder.json
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from chartcheck.ml_logic.data import ALL_LABELS, DATA, LABELS, ROOT
from chartcheck.ml_logic.metrics import COMPARE, TARGETS, bootstrap_ci, evaluate, paired_diff_ci, selection_score, thresholds

SEED = 42
SYNTH_WEIGHT = 0.3  # total weight of synthetic charts relative to real ones
log = logging.getLogger("ladder")


# --- one model: a logistic regression per target -------------------------------------------------------------------

def _one_target(A, y, B, w, C, balanced):
    if y.sum() < 3 or y.sum() > len(y) - 3:
        return np.full(len(B), np.average(y, weights=w) if w is not None else y.mean(), np.float32)
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if balanced else None)
    m.fit(A, y, sample_weight=w)
    return m.predict_proba(B)[:, 1].astype(np.float32)


def fit_predict(Xtr, Ytr, Xte, w=None, C=0.05, balanced=False) -> np.ndarray:
    from joblib import Parallel, delayed
    s = StandardScaler().fit(Xtr, sample_weight=w)
    A, B = s.transform(Xtr).astype(np.float32), s.transform(Xte).astype(np.float32)
    cols = Parallel(n_jobs=4)(delayed(_one_target)(A, Ytr[:, j], B, w, C, balanced) for j in range(len(TARGETS)))
    return np.column_stack(cols)


def coral(Xs: np.ndarray, Xr: np.ndarray, eps: float = 1.0) -> np.ndarray:
    """Align synthetic features to real ones: whiten with the synthetic covariance, colour with the real one."""
    def mpow(C, a):
        v, U = np.linalg.eigh(C)
        return (U * np.clip(v, 1e-6, None) ** a) @ U.T
    Cs = np.cov(Xs, rowvar=False) + eps * np.eye(Xs.shape[1])
    Cr = np.cov(Xr, rowvar=False) + eps * np.eye(Xr.shape[1])
    return (Xs - Xs.mean(0)) @ mpow(Cs, -0.5) @ mpow(Cr, 0.5) + Xr.mean(0)


def inlp(X: np.ndarray, site: np.ndarray, n_iter: int = 8) -> np.ndarray:
    """Iterative nullspace projection: repeatedly learn a linear "which website?" classifier and remove its directions.
    Returns the projection matrix (fitted on training charts only)."""
    d = X.shape[1]
    P = np.eye(d, dtype=np.float32)
    Xs = StandardScaler().fit_transform(X)
    for _ in range(n_iter):
        clf = LogisticRegression(C=0.1, max_iter=2000).fit(Xs @ P, site)
        W = np.atleast_2d(clf.coef_)
        Q, _ = np.linalg.qr(W.T)
        P = P @ (np.eye(d, dtype=np.float32) - Q @ Q.T)
    return P


def big_site(df: pd.DataFrame) -> np.ndarray:
    big = {"64.media.tumblr.com", "i.redd.it", "raw.githubusercontent.com", "i.imgur.com"}
    return df.site.where(df.site.isin(big), "other").to_numpy()


def synth_weights(kind: str, Xr, Xs, df_r, df_s) -> np.ndarray:
    """Weights for the synthetic rows: equal, matched to the real mix of chart type x first label, or importance p/(1-p)."""
    if kind == "naive":
        w = np.ones(len(Xs))
    elif kind == "matched":
        cell = lambda d: d.chart_type.map(lambda c: c[0] if len(c) else "none") + "|" + d.labels.map(lambda m: m[0] if len(m) else "clean")  # noqa: E731
        r, s = cell(df_r).value_counts(normalize=True), cell(df_s).value_counts(normalize=True)
        w = cell(df_s).map(lambda c: r.get(c, 0.0) / s[c]).to_numpy()
    elif kind == "importance":
        dom = LogisticRegression(C=0.05, max_iter=2000).fit(
            StandardScaler().fit_transform(np.vstack([Xr, Xs])), np.r_[np.ones(len(Xr)), np.zeros(len(Xs))])
        sc = StandardScaler().fit(np.vstack([Xr, Xs]))
        p = dom.predict_proba(sc.transform(Xs))[:, 1]
        w = np.clip(p / (1 - p), 0, 20)
    else:
        raise ValueError(kind)
    return w / max(w.sum(), 1e-9) * SYNTH_WEIGHT * len(Xr)


# --- the CV loop ---------------------------------------------------------------------------------------------------

def run(df: pd.DataFrame, E: np.ndarray, track: str, synth: str | None = None, use_coral: bool = False, balanced=False,
        extra: np.ndarray | None = None, site_balance: bool = False, remove_site: bool = False, curate: bool = False,
        drop: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """OOF predictions on the track's training charts and test predictions from a model on all of them."""
    X = E if extra is None else np.hstack([E, extra])
    tr = np.flatnonzero(df[track].eq("train").to_numpy())
    te = np.flatnonzero(df[track].eq("test").to_numpy())
    sy = np.flatnonzero(df.source.eq("synth").to_numpy() & ~df.official.eq("val").to_numpy())
    Y = df[TARGETS].to_numpy()
    folds = df[f"{track}_fold"].to_numpy()

    if curate:  # one chart, one label set: true duplicates in the fitting data share the union of their labels
        Y = Y.copy()

    def curated(fit_idx):
        Yf = Y[fit_idx].copy()
        if curate:
            g = df.dup.to_numpy()[fit_idx]
            frame = pd.DataFrame(Yf).assign(g=g)
            union = frame.groupby("g").transform("max").to_numpy()
            has = g >= 0
            Yf[has] = union[has]
        return Yf

    def one(fit_idx, pred_idx):
        if drop is not None:  # likely mislabelled training charts are left out of the fit (never out of the evaluation)
            fit_idx = fit_idx[~drop[fit_idx]]
        Xa = X
        if remove_site:  # the projection is learned on the fitting charts only
            sc = StandardScaler().fit(X[fit_idx])
            Pm = inlp(X[fit_idx], big_site(df.iloc[fit_idx]))
            Xa = sc.transform(X) @ Pm
        Xf, Yf, w = Xa[fit_idx], curated(fit_idx), None
        if site_balance:
            from chartcheck.gpu.finetune import site_weights
            w = site_weights(df.iloc[fit_idx])
        if synth:
            Xs = coral(Xa[sy], Xa[fit_idx]) if use_coral else Xa[sy]
            ws = synth_weights(synth, Xa[fit_idx], Xs, df.iloc[fit_idx], df.iloc[sy])
            keep = ws > 0
            Xf, Yf = np.vstack([Xf, Xs[keep]]), np.vstack([Yf, Y[sy][keep]])
            w = np.r_[np.ones(len(fit_idx)) if w is None else w, ws[keep]]
        return fit_predict(Xf, Yf, Xa[pred_idx], w=w, balanced=balanced)

    oof = np.zeros((len(tr), len(TARGETS)), np.float32)
    for k in range(5):
        f_fit, f_pred = tr[folds[tr] != k], tr[folds[tr] == k]
        oof[folds[tr] == k] = one(f_fit, f_pred)
    return oof, one(tr, te)


def _aux_targets(df: pd.DataFrame) -> pd.DataFrame:
    from chartcheck.ml_logic.data import AUX
    first = df.chart_type.map(lambda c: c[0] if len(c) else "none")
    T = df[AUX].copy()
    for ct in ("bar chart", "line chart", "pie chart", "scatter plot", "map"):
        T[f"type_{ct}"] = (first == ct).astype(float)
    return T


def auxiliary(df: pd.DataFrame, E: np.ndarray) -> np.ndarray:
    """Probabilities of the auxiliary attributes for every chart, from heads fitted on synthetic training charts only."""
    sy = np.flatnonzero(df.source.eq("synth").to_numpy() & ~df.official.eq("val").to_numpy())
    T = _aux_targets(df)
    s = StandardScaler().fit(E[sy])
    out = []
    for c in T.columns:
        y = T[c].to_numpy()[sy]
        if y.sum() < 20:
            continue
        m = LogisticRegression(C=0.05, max_iter=2000).fit(s.transform(E[sy]), y)
        out.append(m.predict_proba(s.transform(E))[:, 1])
    return np.column_stack(out)


def aux_check(df: pd.DataFrame, E: np.ndarray) -> dict:
    """How well the auxiliary heads work on held-out synthetic charts (synthetic val) and, for chart type, on real ones."""
    from sklearn.metrics import roc_auc_score
    sy = df.source.eq("synth").to_numpy() & ~df.official.eq("val").to_numpy()
    sv = df.source.eq("synth").to_numpy() & df.official.eq("val").to_numpy()
    rl = df.source.eq("real").to_numpy()
    T = _aux_targets(df)
    s = StandardScaler().fit(E[sy])
    out = {}
    for c in T.columns:
        y = T[c].to_numpy()
        if y[sy].sum() < 20:
            continue
        m = LogisticRegression(C=0.05, max_iter=2000).fit(s.transform(E[sy]), y[sy])
        r = {"synthetic_val_roc_auc": float(roc_auc_score(y[sv], m.predict_proba(s.transform(E[sv]))[:, 1])) if 0 < y[sv].mean() < 1 else None}
        if c.startswith("type_") and 0 < np.nanmean(y[rl]) < 1:
            r["real_roc_auc"] = float(roc_auc_score(y[rl], m.predict_proba(s.transform(E[rl]))[:, 1]))
        out[c] = r
    return out


def true_duplicates(df: pd.DataFrame, clip: np.ndarray, cos: float = 0.95) -> np.ndarray:
    """Duplicate ids: same perceptual-hash group AND CLIP cosine >= `cos` (the hash alone merges different white-background
    charts). -1 for charts without a duplicate."""
    E = clip / np.linalg.norm(clip, axis=1, keepdims=True)
    dup = np.full(len(df), -1)
    real = df.source.eq("real").to_numpy()
    for g, idx in df[real].groupby("group").indices.items():
        rows = df.index[real][idx]
        if len(rows) < 2:
            continue
        S = E[rows] @ E[rows].T
        parent = list(range(len(rows)))

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if S[i, j] >= cos:
                    parent[find(j)] = find(i)
        roots = np.array([find(i) for i in range(len(rows))])
        for r in np.unique(roots):
            members = rows[roots == r]
            if len(members) > 1:
                dup[members] = members[0]
    return dup


def reviewed_labels(df: pd.DataFrame, track: str) -> pd.DataFrame | None:
    """Apply data/curation/review_*.csv to the track's training charts (relabel / add); None if there is no review."""
    files = sorted((DATA / "curation").glob("review_*.csv"))
    if not files:
        return None
    rev = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("key", keep="last")
    rev = rev[rev.decision.isin(["relabel", "add"])]
    out = df.copy()
    train = out[track].eq("train")
    for r in rev.itertuples():
        m = train & out.key.eq(r.key)
        if not m.any():
            continue
        new = [x for x in str(r.new_labels).split(";") if x and x != "nan"]
        for lab in ALL_LABELS:
            out.loc[m, lab] = int(lab in new) if r.decision == "relabel" else max(int(out.loc[m, lab].iloc[0]), int(lab in new))
        out.loc[m, "misleading"] = int(out.loc[m, ALL_LABELS].to_numpy().any())
    return out


def haiku(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """Claude Haiku 5.5's answers (data/vlm/haiku.jsonl) as (features, zero-shot probabilities in TARGETS order).
    Real charts only; synthetic and unanswered rows get zeros / the neutral 0.5."""
    import json as _json
    path = DATA / "vlm" / "haiku.jsonl"
    if not path.exists():
        return None
    ans = {}
    for line in path.read_text().splitlines():
        r = _json.loads(line)
        ans[r["key"]] = r["answer"]
    types = ["bar", "line", "pie", "scatter", "map", "area", "table", "other"]
    starts = ["yes", "no", "no_value_axis", "unclear"]
    pies = ["yes", "no", "not_a_pie", "unclear"]
    F = np.zeros((len(df), len(types) + len(starts) + len(pies) + 7 + len(ALL_LABELS)), np.float32)
    P = np.full((len(df), len(TARGETS)), 0.5, np.float32)
    for i, k in enumerate(df.key):
        a = ans.get(k)
        if a is None:
            continue
        conf = float(min(1, max(0, a["confidence"])))
        row = [a["chart_type"] == t for t in types] + [a["y_axis_starts_at_zero"] == t for t in starts] + \
              [a["pie_parts_sum_to_100"] == t for t in pies] + \
              [a["is_3d"], a["has_two_y_axes"], a["y_axis_inverted"], a["uneven_tick_intervals"], np.log1p(max(0, a["number_of_categories"])),
               a["misleading"], conf] + [lab in a["issues"] for lab in ALL_LABELS]  # features: all 12
        F[i] = np.asarray(row, np.float32)
        P[i, 0] = 0.5 * conf + 0.5 * float(a["misleading"])
        P[i, 1:] = [0.6 + 0.4 * conf if lab in a["issues"] else 0.1 * conf for lab in LABELS]
    return F, P


def noisy_labels(df: pd.DataFrame, track: str, oof: np.ndarray, cut: float = 0.1) -> np.ndarray:
    """Confident learning, binary target: a training chart is suspect when the out-of-fold model gives its own label
    a probability below `cut`. Returns a mask over all rows (False outside the track's training charts)."""
    tr = np.flatnonzero(df[track].eq("train").to_numpy())
    y, p = df.misleading.to_numpy()[tr], oof[:, 0]
    own = np.where(y == 1, p, 1 - p)
    mask = np.zeros(len(df), bool)
    mask[tr[own < cut]] = True
    return mask


def stack(df: pd.DataFrame, track: str, members: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Second level: per target, a logistic regression on the members' out-of-fold logits (its own target + "misleading"),
    cross-validated on the same folds; then fitted on all out-of-fold rows and applied to the members' test predictions."""
    tr = df[df[track].eq("train")]
    folds, Y = tr[f"{track}_fold"].to_numpy(), tr[TARGETS].to_numpy()
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
    def feats(parts, j):
        return np.column_stack([logit(P[:, j]) for P in parts] + [logit(P[:, 0]) for P in parts])
    oof_parts, test_parts = [m[0] for m in members], [m[1] for m in members]
    oof2 = np.zeros_like(oof_parts[0])
    test2 = np.zeros_like(test_parts[0])
    for j in range(len(TARGETS)):
        A, B, y = feats(oof_parts, j), feats(test_parts, j), Y[:, j]
        if y.sum() < 5:
            oof2[:, j], test2[:, j] = oof_parts[0][:, j], test_parts[0][:, j]
            continue
        for k in range(5):
            f, v = folds != k, folds == k
            if 0 < y[f].sum() < f.sum():
                oof2[v, j] = LogisticRegression(C=1.0, max_iter=2000).fit(A[f], y[f]).predict_proba(A[v])[:, 1]
        test2[:, j] = LogisticRegression(C=1.0, max_iter=2000).fit(A, y).predict_proba(B)[:, 1]
    return oof2, test2


def website_only(df: pd.DataFrame, track: str) -> tuple[np.ndarray, np.ndarray]:
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[["site"]])
    return run(df, enc.transform(df[["site"]]), track)


def leave_one_website_out(df, E, track) -> dict:
    tr = df[df[track].eq("train")]
    out = {}
    big = {"64.media.tumblr.com": "tumblr", "i.redd.it": "reddit", "raw.githubusercontent.com": "github", "i.imgur.com": "imgur"}
    site = tr.site.map(lambda s: big.get(s, "other"))
    p = np.zeros(len(tr))
    Y = tr[TARGETS].to_numpy()
    for s in site.unique():
        m = (site == s).to_numpy()
        p[m] = fit_predict(E[tr.index[~m]], Y[~m], E[tr.index[m]])[:, 0]
    th = thresholds(tr, np.c_[p, np.zeros((len(tr), len(LABELS)))])["misleading"]
    from sklearn.metrics import f1_score, roc_auc_score
    out["all"] = {"macro_f1": float(f1_score(tr.misleading, p >= th, average="macro")), "roc_auc": float(roc_auc_score(tr.misleading, p))}
    for s in site.unique():
        m = (site == s).to_numpy()
        y = tr.misleading.to_numpy()[m]
        out[s] = {"charts": int(m.sum()), "misleading_share": float(y.mean()), "flagged_share": float((p[m] >= th).mean()),
                  "roc_auc": float(roc_auc_score(y, p[m])) if 0 < y.mean() < 1 else None}
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    df = pd.read_parquet(DATA / "charts.parquet").reset_index(drop=True)
    broken_file = DATA / "curation" / "broken.csv"
    broken = set(pd.read_csv(broken_file).key) if broken_file.exists() else set()
    version = os.getenv("DATA_VERSION", "v1")
    tag = f"_{os.environ['RUN_TAG']}" if os.getenv("RUN_TAG") else ""  # e.g. _drop3: never overwrite the 12-label reports
    if version != "v1":  # curated datasets (v2, v3): training labels curated, broken images out of training
        cur = pd.read_parquet(DATA / f"charts_{version}.parquet").reset_index(drop=True)
        assert (cur.key.to_numpy() == df.key.to_numpy()).all()
        df = cur
    keep = None
    if os.getenv("SMOKE_SYNTH"):  # quick check of the code paths: all real charts (they come first), a few synthetic ones
        rng0 = np.random.default_rng(0)
        real_n = int(df.source.eq("real").sum())
        syn = rng0.choice(np.arange(real_n, len(df)), int(os.environ["SMOKE_SYNTH"]), replace=False)
        keep = np.r_[np.arange(real_n), np.sort(syn)]
        df = df.iloc[keep].reset_index(drop=True)
    emb_dir = Path(os.getenv("EMB_DIR", DATA / "emb"))
    if (emb_dir / "clip_b32.npy").exists():
        raw_clip = np.load(emb_dir / "clip_b32.npy")
        df["dup"] = true_duplicates(df, raw_clip if keep is None else raw_clip[keep])
    else:
        df["dup"] = -1
    log.info("true duplicates: %d charts in %d sets", int((df.dup >= 0).sum()), int(df.loc[df.dup >= 0, "dup"].nunique()))
    bank = {p.stem: np.load(p).astype(np.float32) for p in sorted(emb_dir.glob("*.npy"))}
    if os.getenv("ENCODERS"):
        bank = {k: v for k, v in bank.items() if k in os.environ["ENCODERS"].split(",")}
    if keep is not None:
        bank = {k: v[keep] for k, v in bank.items()}
    from sklearn.decomposition import PCA
    pca_info = {}
    for k, v in bank.items():  # 256 dimensions per encoder: same model family for all, 4-5x faster on this CPU
        if v.shape[1] > 256:
            p = PCA(256, random_state=SEED).fit(v)
            bank[k] = p.transform(v).astype(np.float32)
            pca_info[k] = {"from": v.shape[1], "explained_variance": float(p.explained_variance_ratio_.sum())}
    log.info("encoders: %s", {k: v.shape for k, v in bank.items()})
    rep = {"started": datetime.now(timezone.utc).isoformat(), "tracks": {}, "pca": pca_info, "excluded_broken": sorted(broken)}
    df0 = df
    for track in os.getenv("TRACKS", "t1,t2").split(","):
        df = df0
        if version != "v1":  # this track's TRAINING rows take the curated targets; its test rows keep the original labels
            df = df0.copy()
            train = df[track].eq("train")
            for t in TARGETS:
                df.loc[train, t] = df.loc[train, f"{t}__c"]
            df.loc[train & df.broken, track] = "excluded"
        tr, te = df[df[track].eq("train")], df[df[track].eq("test")]
        R, preds = {}, {}

        def record(name, oof, test):
            th = thresholds(tr, oof)
            ev = evaluate(tr, oof, th)
            R[name] = {"cv": ev, "score": selection_score(ev)}
            preds[name] = (oof, test, th)
            log.info("%s %-45s recall@10%%FA %.3f  hit@2 %.3f  binary macro-F1 %.3f  inside reddit %s", track, name,
                     ev["binary"]["recall_at_10pct_false_alarms"], ev["hit_at_2"], ev["binary"]["macro_f1"],
                     round(ev["inside_website"].get("reddit", {}).get("roc_auc", float("nan")), 3))

        # E0
        prior = tr[TARGETS].mean().to_numpy()
        record("E0 dummy (label rates)", np.tile(prior, (len(tr), 1)) + np.random.default_rng(SEED).normal(0, 1e-6, (len(tr), len(TARGETS))),
               np.tile(prior, (len(te), 1)))
        record("website only (no image)", *website_only(df, track))
        # E1: real only, each encoder
        for name, E in bank.items():
            record(f"E1 real only: {name}", *run(df, E, track))
        e1 = max((k for k in R if k.startswith("E1")), key=lambda k: R[k]["score"])
        enc = e1.split(": ")[1]
        top2 = sorted((k for k in R if k.startswith("E1")), key=lambda k: -R[k]["score"])[:2]
        if len(top2) == 2:
            a, b = (k.split(": ")[1] for k in top2)
            record(f"E1 real only: {a} + {b}", *run(df, np.hstack([bank[a], bank[b]]), track))
        best_e1 = max((k for k in R if k.startswith("E1")), key=lambda k: R[k]["score"])
        names = best_e1.split(": ")[1].split(" + ")
        E = np.hstack([bank[n] for n in names])
        record(f"E1b weighted loss: {best_e1.split(': ')[1]}", *run(df, E, track, balanced=True))
        # E2-E5: synthetic charts
        record("E2 + synthetic, naive", *run(df, E, track, synth="naive"))
        record("E3 + synthetic, matched mix", *run(df, E, track, synth="matched"))
        record("E4 + synthetic, importance weights", *run(df, E, track, synth="importance"))
        record("E5 + synthetic, CORAL + importance", *run(df, E, track, synth="importance", use_coral=True))
        # E6: what synthetic charts know and real labels don't: chart type and axis facts, learned on synthetic, used as features
        A = auxiliary(df, E)
        record("E6 + auxiliary attributes learned on synthetic", *run(df, E, track, extra=A))
        rep.setdefault("auxiliary_check", aux_check(df, E))
        # E10-E12: take the website out (Juan: push the modelling); judged first of all inside websites
        record("E10 website-balanced weights", *run(df, E, track, site_balance=True))
        record("E11 website removed from embeddings (INLP)", *run(df, E, track, remove_site=True))
        record("E12 balanced weights + website removed", *run(df, E, track, site_balance=True, remove_site=True))
        syn_best = max((k for k in R if k[:2] in ("E2", "E3", "E4", "E5")), key=lambda k: R[k]["score"])
        kind = {"E2": "naive", "E3": "matched", "E4": "importance", "E5": "importance"}[syn_best[:2]]
        record("E13 balanced + website removed + synthetic", *run(df, E, track, synth=kind, use_coral=syn_best.startswith("E5"),
                                                                  site_balance=True, remove_site=True))
        # per-label choice between real-only and the best synthetic step
        syn = max((k for k in R if k[:2] in ("E2", "E3", "E4", "E5")), key=lambda k: R[k]["score"])
        oof_a, te_a, _ = preds[best_e1]
        oof_b, te_b, _ = preds[syn]
        choose = [R[syn]["cv"]["labels"].get(t, {}).get("pr_auc") or 0 if t != "misleading" else R[syn]["cv"]["binary"]["roc_auc"] for t in TARGETS]
        base = [R[best_e1]["cv"]["labels"].get(t, {}).get("pr_auc") or 0 if t != "misleading" else R[best_e1]["cv"]["binary"]["roc_auc"] for t in TARGETS]
        pick = np.array(choose) > np.array(base)
        record("E5b per-label choice (real only vs synthetic)", np.where(pick, oof_b, oof_a), np.where(pick, te_b, te_a))
        # E8: fine-tuned EfficientNetB0 (GPU job), aligned by row
        ft = Path(os.getenv("FT_DIR", DATA / "ft"))
        names_ft = {"imagenet": "EfficientNetB0, ImageNet start", "synth": "EfficientNetB0, synthetic pretraining",
                    "b0bal_synth": "EfficientNetB0, synthetic pretraining, website-balanced",
                    "b3bal_synth": "EfficientNetB3 300 px, synthetic pretraining, website-balanced",
                    "scratch_imagenet": "small CNN from scratch, real charts only", "scratch_synth": "small CNN from scratch, synthetic pretraining"}
        for f_oof in sorted(ft.glob(f"oof_{track}_*.npy")):
            variant = f_oof.stem.removeprefix(f"oof_{track}_")
            f_te = ft / f"test_{track}_{variant}.npy"
            if f_te.exists() and np.load(f_oof).shape[1] != len(TARGETS):  # e.g. 12-label outputs in a DROP_LABELS run
                log.warning("skip %s: %d columns, this run has %d targets (retrain it with the same DROP_LABELS)", f_oof.name, np.load(f_oof).shape[1], len(TARGETS))
            elif f_te.exists():  # align by row: charts excluded later (broken images) are simply skipped
                pos_tr = pd.Series(np.arange(len(np.load(ft / f"rows_{track}_train.npy"))), index=np.load(ft / f"rows_{track}_train.npy"))
                pos_te = pd.Series(np.arange(len(np.load(ft / f"rows_{track}_test.npy"))), index=np.load(ft / f"rows_{track}_test.npy"))
                record(f"E8 fine-tuned {names_ft.get(variant, variant)}", np.load(f_oof)[pos_tr.loc[tr.index].to_numpy()],
                       np.load(f_te)[pos_te.loc[te.index].to_numpy()])
        # E9: ensemble of the best embedding model and the best fine-tuned CNN
        emb_best = max((k for k in R if k.startswith("E") and not k.startswith(("E0", "E8", "E9"))), key=lambda k: R[k]["score"])
        cnn = [k for k in R if k.startswith("E8")]
        if cnn:
            cb = max(cnn, key=lambda k: R[k]["score"])
            record("E9 ensemble (embedding model + fine-tuned CNN)", (preds[emb_best][0] + preds[cb][0]) / 2, (preds[emb_best][1] + preds[cb][1]) / 2)
        # E14: curated training labels (near-duplicates share labels; likely mislabelled charts left out of the fit)
        noisy = noisy_labels(df, track, preds[best_e1][0])
        rep.setdefault("noisy_labels", {})[track] = {"flagged": int(noisy.sum()), "by_site": df[noisy].site.value_counts().to_dict(),
                                                     "flagged_clean_labelled": int((noisy & df.misleading.eq(0)).sum())}
        record("E14a curated labels (near-duplicates merged)", *run(df, E, track, curate=True))
        record("E14b curated labels + likely mislabelled left out", *run(df, E, track, curate=True, drop=noisy))
        # E17-E18: an LLM as a vision model (Claude Haiku 5.5): zero-shot, and its chart facts as features
        hk = haiku(df)
        if hk is not None:
            HF, HP = hk
            record("E17 LLM zero-shot (Claude Haiku 5.5, no training)", HP[tr.index], HP[te.index])
            record("E18 image embedding + LLM chart facts", *run(df, E, track, extra=HF))
        # E15: stacking the best embedding model, the best debiased model and the best fine-tuned CNN
        pool = [k for k in R if k.startswith(("E1", "E2", "E3", "E4", "E5", "E6", "E10", "E11", "E12", "E13", "E14")) and not k.startswith(("E17", "E18", "E19"))]
        picks = [max(pool, key=lambda k: R[k]["score"]), max(pool, key=lambda k: R[k]["cv"]["inside_website"].get("reddit", {}).get("roc_auc", 0))]
        if cnn:
            picks.append(max(cnn, key=lambda k: R[k]["score"]))
        picks = list(dict.fromkeys(picks))
        if len(picks) > 1:
            record("E15 stacked: " + " | ".join(p.split(" ")[0] for p in picks), *stack(df, track, [preds[p][:2] for p in picks]))
        llm = [k for k in R if k.startswith(("E17", "E18"))]
        if llm:
            picks2 = list(dict.fromkeys(picks + llm))
            record("E19 stacked with the LLM: " + " | ".join(p.split(" ")[0] for p in picks2), *stack(df, track, [preds[p][:2] for p in picks2]))
        # the test, once: the dummy, the team's baseline (EfficientNetB0 frozen), the best overall
        chosen = max((k for k in R if not k.startswith(("E0", "website"))), key=lambda k: R[k]["score"])
        inside = lambda k: R[k]["cv"]["inside_website"].get("reddit", {}).get("roc_auc", 0)  # noqa: E731
        chosen_inside = max((k for k in R if not k.startswith(("E0", "website"))), key=inside)
        tested = {}
        # the story, fixed in advance: baseline → from scratch → transfer learning → AI-curated data → refit (+ stacking)
        story = ["E0 dummy (label rates)", "website only (no image)", *[k for k in R if "from scratch" in k],
                 "E1 real only: effb0", best_e1, *[k for k in R if k.startswith("E8") and "from scratch" not in k],
                 *[k for k in R if k.startswith(("E14", "E15", "E17", "E18", "E19"))], chosen, chosen_inside]
        rep["tracks"].setdefault(track, {})
        for name in dict.fromkeys(story):
            if name in preds:
                _, test, th = preds[name]
                ev = evaluate(te, test, th)
                ev["recall_at_10pct_false_alarms_ci95"] = bootstrap_ci(te, test, th, lambda e: e["binary"]["recall_at_10pct_false_alarms"])
                ev["hit_at_2_ci95"] = bootstrap_ci(te, test, th, lambda e: e["hit_at_2"])
                # the real operating point: the threshold chosen on CV (10% false alarms there), applied to the test
                cv_th = R[name]["cv"]["binary"]["threshold_at_10pct_false_alarms"] if name in R else None
                if cv_th is not None:
                    yt, pt = te.misleading.to_numpy(), test[:, 0]
                    ev["at_cv_operating_point"] = {"false_alarms": float((pt[yt == 0] > cv_th).mean()), "recall": float((pt[yt == 1] > cv_th).mean())}
                if "tumblr" in str(te.site.unique()):
                    m = ~te.site.eq("64.media.tumblr.com").to_numpy()
                    ev["without_tumblr"] = evaluate(te[m], test[m], th)["binary"]
                tested[name] = ev
        # test predictions of every story rung, for paired comparisons across data versions (chartcheck.compare)
        joblib.dump({"keys": te.key.to_numpy(), "rungs": {n: (preds[n][1], preds[n][2]) for n in tested}},
                    ROOT / "reports" / f"preds_{version}{tag}_{track}.joblib")
        # is the chosen model above the baselines? Paired bootstrap on the same charts, CV (out-of-fold) and test.
        versus = {}
        for model in dict.fromkeys([chosen, chosen_inside]):
            for base in ("E0 dummy (label rates)", "website only (no image)", "E1 real only: effb0"):
                if base in preds and model in preds and base != model:
                    versus[f"{model} vs {base}"] = {
                        "cv": {k: paired_diff_ci(tr, preds[model][0], preds[model][2], preds[base][0], preds[base][2], f) for k, f in COMPARE.items()},
                        "test": {k: paired_diff_ci(te, preds[model][1], preds[model][2], preds[base][1], preds[base][2], f) for k, f in COMPARE.items()}}
                    log.info("%s %s vs %s (test): %s", track, model, base, {k: v["beats"] for k, v in versus[f"{model} vs {base}"]["test"].items()})
        rep["tracks"].setdefault(track, {})
        rep["tracks"][track] = {"versus_baselines": versus, "train_charts": len(tr), "test_charts": len(te), "cv": R, "chosen": chosen, "chosen_inside_website": chosen_inside, "test": tested,
                                "leave_one_website_out": leave_one_website_out(df, E, track)}
        if track == "t1" and not tag:  # the API's heads: only from the 12-label run
            joblib.dump({"encoders": names, "chosen": chosen, "thresholds": preds[best_e1][2]}, ROOT / "models" / "heads_meta.joblib") if (ROOT / "models").exists() else None
    rep["seconds"] = time.perf_counter() - t0
    rep["scored_at"] = datetime.now(timezone.utc).isoformat()
    (ROOT / "reports").mkdir(exist_ok=True)
    rep["data_version"] = version
    (ROOT / "reports" / os.getenv("LADDER_OUT", f"ladder_{version}{tag}.json")).write_text(json.dumps(rep, indent=1, default=float))
    log.info("done in %.0f s", rep["seconds"])


if __name__ == "__main__":
    main()
