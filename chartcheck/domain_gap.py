"""How far are synthetic charts from real ones? Frozen embeddings (no training), every chart one point.

  1. Maps: PCA (linear, honest about distances) and UMAP (neighbourhoods) in 2D and 3D, real vs synthetic.
  2. A number for the gap: a logistic regression told to tell real from synthetic (5-fold ROC-AUC; 0.5 = same
     distribution, 1.0 = two worlds), overall and within each chart type (so the type mix doesn't explain it).
  3. Neighbours: of each real chart's 10 nearest charts, how many are synthetic (vs the share expected by chance).
  4. Statistics (added 2026-12-04):
       - PCA explained variance: how many directions hold the charts' variation (scree, PCs for 90%);
       - MMD two-sample test (RBF kernel, permutation p-value): are the two clouds the same distribution?
       - Kolmogorov–Smirnov per principal component (top 10, Benjamini–Hochberg corrected): along which
         directions do the two groups differ, and by how much (KS statistic, Cohen's d);
       - a null check: the same tests on two random halves of the REAL charts, i.e. what "no gap" looks like.

    uv run --with umap-learn --with matplotlib --with plotly python -m chartcheck.domain_gap
        → reports/domain_gap.{json,html,png} + reports/domain_gap_stats.png
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chartcheck.ml_logic.data import DATA, ROOT

log = logging.getLogger("domain_gap")
ENCODERS = {"siglip_so400m": "SigLIP so400m", "effb0": "EfficientNetB0"}
N_SYNTH = 4000
COL = {"real": "#1f3a5f", "synth": "#e8743b"}
NAME = {"real": "real", "synth": "synthetic"}


def unit(X: np.ndarray) -> np.ndarray:
    """Scale every embedding to length 1, so distances compare directions (what the encoder 'means'), not norms."""
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def gap_auc(X: np.ndarray, y: np.ndarray) -> float:
    """Classifier two-sample test: 5-fold ROC-AUC of a logistic regression telling group 1 from group 0.

    0.5 means the classifier cannot tell the groups apart (same distribution as far as a linear model can see);
    1.0 means every chart is recognised as real or synthetic.
    """
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


@dataclass
class DistributionGap:
    """Statistical comparison of two groups of embeddings (here: real charts = 0, synthetic charts = 1).

    Attributes:
        X: unit-normalised embeddings, one row per chart.
        y: group of each row (0 = real, 1 = synthetic).
        seed: random seed for subsampling and permutations (results are reproducible).
        n_pcs: number of principal components kept for the tests and the maps.
    """

    X: np.ndarray
    y: np.ndarray
    seed: int = 0
    n_pcs: int = 50
    pca: PCA = field(init=False)
    Z: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        # One PCA on the pooled charts: both groups are described in the same coordinates.
        self.pca = PCA(min(self.X.shape), random_state=self.seed).fit(self.X)
        self.Z = self.pca.transform(self.X)[:, : self.n_pcs]

    # ---- 1. how many directions matter -------------------------------------------------------------------
    def explained_variance(self) -> dict:
        """Scree numbers: share of variance per PC, cumulative share, and PCs needed for 80/90/95%."""
        ratio = self.pca.explained_variance_ratio_
        cum = np.cumsum(ratio)
        return {"first_10": [round(float(r), 4) for r in ratio[:10]],
                "cumulative_at": {str(k): round(float(cum[k - 1]), 4) for k in (2, 3, 10, 50)},
                "pcs_for": {f"{int(q * 100)}%": int(np.searchsorted(cum, q) + 1) for q in (0.8, 0.9, 0.95)},
                "dimensions": int(self.X.shape[1])}

    # ---- 2. are the two clouds the same distribution? ----------------------------------------------------
    def mmd_test(self, X: np.ndarray, y: np.ndarray, n_per_group: int = 800, permutations: int = 300) -> dict:
        """Maximum mean discrepancy with an RBF kernel, p-value by permutation.

        MMD² is ~0 when two samples come from the same distribution. The permutation test shuffles the group
        labels many times to see how large MMD² gets by chance; p = share of shuffles at least as large as the
        real value (with the usual +1 correction, so the smallest possible p is 1 / (permutations + 1)).
        """
        rng = np.random.default_rng(self.seed)
        # Subsample: the kernel matrix is n², and 800 per group is plenty for a clear answer.
        a = rng.choice(np.flatnonzero(y == 0), min(n_per_group, int((y == 0).sum())), replace=False)
        b = rng.choice(np.flatnonzero(y == 1), min(n_per_group, int((y == 1).sum())), replace=False)
        S = np.r_[X[a], X[b]]
        d2 = cdist(S, S, "sqeuclidean")
        # Median heuristic: the kernel width is the median pairwise distance (no tuning, standard choice).
        K = np.exp(-d2 / np.median(d2[d2 > 0]))
        n = len(a)

        def mmd2(idx: np.ndarray) -> float:
            """Unbiased-enough MMD² for a split of the pooled sample into first n (group 0) and the rest."""
            i, j = idx[:n], idx[n:]
            return float(K[np.ix_(i, i)].mean() + K[np.ix_(j, j)].mean() - 2 * K[np.ix_(i, j)].mean())

        observed = mmd2(np.arange(len(S)))
        null = np.array([mmd2(rng.permutation(len(S))) for _ in range(permutations)])
        return {"mmd2": observed, "null_mean": float(null.mean()), "null_max": float(null.max()),
                "p_value": float((1 + (null >= observed).sum()) / (1 + permutations)),
                "permutations": permutations, "n_per_group": n}

    # ---- 3. along which directions do they differ? -------------------------------------------------------
    def ks_per_pc(self, Z: np.ndarray, y: np.ndarray, top: int = 10) -> list[dict]:
        """Kolmogorov–Smirnov test per principal component, Benjamini–Hochberg corrected across the `top` PCs.

        KS compares the whole 1-D distribution of each PC (not only the mean); the statistic is the largest gap
        between the two cumulative distributions (0 = identical, 1 = no overlap). Cohen's d adds the shift of the
        means in units of the pooled standard deviation.
        """
        rows = []
        for k in range(top):
            r, s = Z[y == 0, k], Z[y == 1, k]
            ks = stats.ks_2samp(r, s)
            d = (s.mean() - r.mean()) / np.sqrt((r.var(ddof=1) + s.var(ddof=1)) / 2)
            rows.append({"pc": k + 1, "explained": round(float(self.pca.explained_variance_ratio_[k]), 4),
                         "ks": round(float(ks.statistic), 3), "p": float(ks.pvalue), "cohen_d": round(float(d), 2)})
        # BH: sort p-values, scale by m / rank, enforce monotonicity from the end.
        p = np.array([r["p"] for r in rows])
        order = np.argsort(p)
        adj = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        for rank, i in enumerate(order):
            rows[i]["p_bh"] = float(min(adj[rank], 1.0))
        return rows

    # ---- all of it, plus the "no gap" reference ----------------------------------------------------------
    def report(self) -> dict:
        """Run every test on real vs synthetic, and the same tests on two random halves of the real charts."""
        out = {"pca": self.explained_variance(),
               "mmd": self.mmd_test(self.Z, self.y),
               "ks": self.ks_per_pc(self.Z, self.y)}
        # Null reference: split the real charts at random into two groups. Any 'gap' found here is noise, so it
        # shows the size of numbers to expect when two samples really come from one distribution.
        rng = np.random.default_rng(self.seed + 1)
        real = np.flatnonzero(self.y == 0)
        half = np.zeros(len(real), int)
        half[rng.permutation(len(real))[: len(real) // 2]] = 1
        Zr = self.Z[real]
        out["null_real_halves"] = {"classifier_auc": gap_auc(Zr, half),
                                   "mmd": self.mmd_test(Zr, half),
                                   "ks_max": max(r["ks"] for r in self.ks_per_pc(Zr, half))}
        return out


def stats_figure(stats_by_encoder: dict, maps: dict, sub: pd.DataFrame, path) -> None:
    """Slide picture: per encoder, the scree curve, PC1 × PC2 and the KS statistic per PC (real vs synthetic)."""
    fig, ax = plt.subplots(len(stats_by_encoder), 3, figsize=(15, 4.4 * len(stats_by_encoder)))
    ax = np.atleast_2d(ax)
    for i, (label, st) in enumerate(stats_by_encoder.items()):
        # (a) scree: cumulative explained variance of the first 50 PCs
        cum = np.cumsum(st["_ratio"][:50])
        ax[i, 0].plot(np.arange(1, len(cum) + 1), cum, color="#333")
        ax[i, 0].axhline(0.9, ls=":", c="#999")
        ax[i, 0].set(title=f"{label}: cumulative explained variance", xlabel="principal components", ylim=(0, 1))
        # (b) the two clouds on the first two PCs
        for s in ("synth", "real"):
            P = maps[label]["pca2"][(sub.source == s).to_numpy()]
            ax[i, 1].scatter(P[:, 0], P[:, 1], s=3, alpha=0.4, c=COL[s], label=NAME[s], linewidths=0)
        ax[i, 1].set(title=f"PC1 × PC2 (MMD p = {st['mmd']['p_value']:.3f})", xticks=[], yticks=[])
        ax[i, 1].legend(markerscale=5, frameon=False)
        # (c) KS statistic per PC, real vs synthetic, against the real-halves null
        ks = [r["ks"] for r in st["ks"]]
        ax[i, 2].bar(np.arange(1, len(ks) + 1), ks, color=COL["synth"])
        ax[i, 2].axhline(st["null_real_halves"]["ks_max"], ls="--", c=COL["real"], label="largest KS, real vs real")
        ax[i, 2].set(title="KS statistic per PC (0 = same, 1 = no overlap)", xlabel="principal component", ylim=(0, 1))
        ax[i, 2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    """Load embeddings, run maps + statistics for each encoder, write JSON, PNGs and the interactive HTML."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import umap

    df = pd.read_parquet(DATA / "charts.parquet")
    df["type"] = df.chart_type.map(lambda t: t[0] if len(t) else "other")
    rng = np.random.default_rng(42)
    keep = np.r_[np.flatnonzero(df.source == "real"), rng.choice(np.flatnonzero(df.source == "synth"), N_SYNTH, replace=False)]
    sub = df.iloc[keep].reset_index(drop=True)
    y = (sub.source == "synth").to_numpy().astype(int)
    out = {"charts": {"real": int((y == 0).sum()), "synthetic": int(y.sum())},
           "chart_type_share": pd.crosstab(sub.type, sub.source, normalize="columns").round(3).to_dict(), "encoders": {}}
    maps, stats_fig = {}, {}
    for enc, label in ENCODERS.items():
        X = unit(np.load(DATA / "emb" / f"{enc}.npy", mmap_mode="r")[keep].astype(np.float32))
        gap = DistributionGap(X, y)
        Z = gap.Z
        res = {"real_vs_synthetic_auc": gap_auc(Z, y), "auc_within_type": {}}
        for t, g in sub.groupby("type"):
            if min((g.source == "real").sum(), (g.source == "synth").sum()) >= 100:
                res["auc_within_type"][t] = gap_auc(Z[g.index], y[g.index])
        nn = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z[y == 0], return_distance=False)[:, 1:]
        res["real_neighbours_synthetic_share"] = float(y[nn].mean())
        res["expected_by_chance"] = float(y.mean())
        res["statistics"] = gap.report()
        log.info("%s: AUC %.3f, MMD p %.4f, PCs for 90%% %s", label, res["real_vs_synthetic_auc"],
                 res["statistics"]["mmd"]["p_value"], res["statistics"]["pca"]["pcs_for"]["90%"])
        out["encoders"][label] = res
        stats_fig[label] = {**res["statistics"], "_ratio": gap.pca.explained_variance_ratio_}
        maps[label] = {"pca2": Z[:, :2], "pca3": Z[:, :3],
                       "umap2": umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(Z),
                       "umap3": umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(Z)}
    (ROOT / "reports" / "domain_gap.json").write_text(json.dumps(out, indent=1))
    stats_figure(stats_fig, maps, sub, ROOT / "reports" / "domain_gap_stats.png")

    # static 2D for slides: rows = encoder, cols = PCA / UMAP
    fig, ax = plt.subplots(2, 2, figsize=(12, 11))
    for i, label in enumerate(ENCODERS.values()):
        for j, kind in enumerate(("pca2", "umap2")):
            a = ax[i, j]
            for s in ("synth", "real"):
                P = maps[label][kind][sub.source == s]
                a.scatter(P[:, 0], P[:, 1], s=3, alpha=0.45, c=COL[s], label=NAME[s], linewidths=0)
            auc = out["encoders"][label]["real_vs_synthetic_auc"]
            a.set_title(f"{label} · {'PCA' if kind == 'pca2' else 'UMAP'}  (real vs synthetic AUC {auc:.2f})", fontsize=11)
            a.set_xticks([]), a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
    ax[0, 0].legend(markerscale=5, frameon=False)
    fig.suptitle(f"{len(sub) - y.sum():,} real vs {y.sum():,} synthetic charts, frozen embeddings", fontsize=13)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "domain_gap.png", dpi=130)

    # interactive: 2D and 3D UMAP per encoder, colour = source; second set coloured by chart type
    figs = []
    for label in ENCODERS.values():
        f = make_subplots(rows=1, cols=2, specs=[[{"type": "xy"}, {"type": "scene"}]],
                          subplot_titles=(f"{label} · UMAP 2D", f"{label} · UMAP 3D (drag to rotate)"))
        for s in ("synth", "real"):
            m = (sub.source == s).to_numpy()
            hover = (NAME[s] + " · " + sub.type[m] + " · " + sub.labels[m].map(lambda l: ", ".join(l) or "clean")).tolist()
            P2, P3 = maps[label]["umap2"][m], maps[label]["umap3"][m]
            f.add_trace(go.Scattergl(x=P2[:, 0], y=P2[:, 1], mode="markers", name=NAME[s], legendgroup=s, text=hover,
                                     hoverinfo="text", marker=dict(size=3, color=COL[s], opacity=0.55)), 1, 1)
            f.add_trace(go.Scatter3d(x=P3[:, 0], y=P3[:, 1], z=P3[:, 2], mode="markers", name=NAME[s], legendgroup=s,
                                     showlegend=False, text=hover, hoverinfo="text",
                                     marker=dict(size=1.8, color=COL[s], opacity=0.6)), 1, 2)
        f.update_layout(height=620, template="plotly_white", legend=dict(itemsizing="constant"))
        f.update_xaxes(visible=False), f.update_yaxes(visible=False)
        figs.append(f)
    types = sub.type.value_counts().index[:6]
    pal = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]
    f = make_subplots(rows=1, cols=2, subplot_titles=("real charts, by chart type", "synthetic charts, by chart type"))
    P = maps["SigLIP so400m"]["umap2"]
    for c, s in enumerate(("real", "synth"), 1):
        for t, col in zip(types, pal):
            m = ((sub.source == s) & (sub.type == t)).to_numpy()
            f.add_trace(go.Scattergl(x=P[m, 0], y=P[m, 1], mode="markers", name=t, legendgroup=t, showlegend=c == 1,
                                     marker=dict(size=3, color=col, opacity=0.6)), 1, c)
    f.update_layout(height=520, template="plotly_white", title="SigLIP UMAP (same map), split by source",
                    legend=dict(itemsizing="constant"))
    f.update_xaxes(visible=False), f.update_yaxes(visible=False)
    figs.append(f)

    rows = "".join(f"<tr><td>{k}</td><td>{v['real_vs_synthetic_auc']:.3f}</td><td>{100 * v['real_neighbours_synthetic_share']:.1f}% "
                   f"(chance {100 * v['expected_by_chance']:.1f}%)</td><td>{', '.join(f'{t} {a:.2f}' for t, a in v['auc_within_type'].items())}</td>"
                   f"<td>{v['statistics']['mmd']['p_value']:.4f} (real halves {v['statistics']['null_real_halves']['mmd']['p_value']:.2f})</td>"
                   f"<td>{v['statistics']['pca']['pcs_for']['90%']}</td></tr>"
                   for k, v in out["encoders"].items())
    html = ["<html><head><meta charset='utf-8'><title>Synthetic vs real charts</title><style>body{font-family:system-ui;"
            "max-width:1200px;margin:2em auto;color:#222}td,th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left}"
            "</style></head><body><h1>Synthetic vs real charts: how far apart?</h1>",
            f"<p>{out['charts']['real']:,} real and {out['charts']['synthetic']:,} synthetic charts (random sample), frozen "
            "embeddings, no training. AUC = how well a logistic regression tells real from synthetic (0.5 = same "
            "distribution, 1.0 = two separate worlds). MMD p = permutation test of 'same distribution' (the real-halves "
            "value shows what no gap looks like).</p><table><tr><th>encoder</th><th>real vs synthetic AUC</th>"
            "<th>real chart's 10 neighbours that are synthetic</th><th>AUC within chart type</th><th>MMD p</th>"
            "<th>PCs for 90% variance</th></tr>", rows, "</table>"]
    for i, f in enumerate(figs):
        html.append(f.to_html(full_html=False, include_plotlyjs="inline" if i == 0 else False))
    html.append("</body></html>")
    (ROOT / "reports" / "domain_gap.html").write_text("".join(html))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "statistics"} | {"statistics": {
        "pca": v["statistics"]["pca"], "mmd": v["statistics"]["mmd"], "null": v["statistics"]["null_real_halves"]}}
        for k, v in out["encoders"].items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
