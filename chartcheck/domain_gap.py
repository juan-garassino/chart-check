"""How far are synthetic charts from real ones? Frozen embeddings (no training), every chart one point.

  1. Maps: PCA (linear, honest about distances) and UMAP (neighbourhoods) in 2D and 3D, real vs synthetic.
  2. A number for the gap: a logistic regression told to tell real from synthetic (5-fold ROC-AUC; 0.5 = same
     distribution, 1.0 = two worlds), overall and within each chart type (so the type mix doesn't explain it).
  3. Neighbours: of each real chart's 10 nearest charts, how many are synthetic (vs the share expected by chance).

    uv run --with umap-learn python -m chartcheck.domain_gap   → reports/domain_gap.{json,html,png}
"""
from __future__ import annotations

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chartcheck.ml_logic.data import DATA, ROOT

log = logging.getLogger("domain_gap")
ENCODERS = {"siglip_so400m": "SigLIP so400m", "effb0": "EfficientNetB0"}
N_SYNTH = 4000
COL = {"real": "#1f3a5f", "synth": "#e8743b"}
NAME = {"real": "real", "synth": "synthetic"}


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def gap_auc(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def main() -> None:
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
    maps = {}
    for enc, label in ENCODERS.items():
        X = unit(np.load(DATA / "emb" / f"{enc}.npy", mmap_mode="r")[keep].astype(np.float32))
        Z = PCA(50, random_state=0).fit_transform(X)
        res = {"real_vs_synthetic_auc": gap_auc(Z, y), "auc_within_type": {}}
        for t, g in sub.groupby("type"):
            if min((g.source == "real").sum(), (g.source == "synth").sum()) >= 100:
                res["auc_within_type"][t] = gap_auc(Z[g.index], y[g.index])
        nn = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z[y == 0], return_distance=False)[:, 1:]
        res["real_neighbours_synthetic_share"] = float(y[nn].mean())
        res["expected_by_chance"] = float(y.mean())
        log.info("%s: %s", label, res)
        out["encoders"][label] = res
        maps[label] = {"pca2": Z[:, :2], "pca3": Z[:, :3],
                       "umap2": umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(Z),
                       "umap3": umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(Z)}
    (ROOT / "reports" / "domain_gap.json").write_text(json.dumps(out, indent=1))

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
                   f"(chance {100 * v['expected_by_chance']:.1f}%)</td><td>{', '.join(f'{t} {a:.2f}' for t, a in v['auc_within_type'].items())}</td></tr>"
                   for k, v in out["encoders"].items())
    html = ["<html><head><meta charset='utf-8'><title>Synthetic vs real charts</title><style>body{font-family:system-ui;"
            "max-width:1200px;margin:2em auto;color:#222}td,th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left}"
            "</style></head><body><h1>Synthetic vs real charts: how far apart?</h1>",
            f"<p>{out['charts']['real']:,} real and {out['charts']['synthetic']:,} synthetic charts (random sample), frozen "
            "embeddings, no training. AUC = how well a logistic regression tells real from synthetic (0.5 = same "
            "distribution, 1.0 = two separate worlds).</p><table><tr><th>encoder</th><th>real vs synthetic AUC</th>"
            "<th>real chart's 10 neighbours that are synthetic</th><th>AUC within chart type</th></tr>", rows, "</table>"]
    for i, f in enumerate(figs):
        html.append(f.to_html(full_html=False, include_plotlyjs="inline" if i == 0 else False))
    html.append("</body></html>")
    (ROOT / "reports" / "domain_gap.html").write_text("".join(html))
    print(json.dumps(out["encoders"], indent=1))


if __name__ == "__main__":
    main()
