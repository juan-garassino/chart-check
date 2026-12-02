"""Next steps after the ladder, data v1, both tracks. Each new rung is compared on the same test charts, paired.

  E15  best pure ML (stack: embedding model + fine-tuned CNN)  ┐ rebuilt here and checked against reports/ladder_v1.json
  E19  stack with the LLM (Haiku zero-shot + Haiku facts)      ┘
  E20  Haiku as teacher: a ridge model learns Haiku's chart facts from the image embedding (out-of-fold on training
       charts); the PREDICTED facts are the extra features. No LLM call at serving time.
  E21  pure ML stack + E20
  E22  SigLIP so400m fine-tuned on GPU (data/ft_next/, t2 only), alone and stacked (E23)
  E24  OCR axis reading (data/ocr/), stacked (when present)
  E26  zoomed views: frozen SigLIP on 4 full-resolution quadrants (data/emb_crops/), E27 everything stacked

    uv run python -m chartcheck.next_steps      # → reports/next_steps.json
"""
from __future__ import annotations

import json
import os
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chartcheck.ladder import SEED, haiku, noisy_labels, run, stack, true_duplicates
from chartcheck.ml_logic.data import DATA, ROOT
from chartcheck.ml_logic.metrics import COMPARE, TARGETS, evaluate, paired_diff_ci, selection_score, thresholds

log = logging.getLogger("next_steps")
FT = {"synth": "EfficientNetB0, synthetic pretraining", "imagenet": "EfficientNetB0, ImageNet start",
      "b3bal_synth": "EfficientNetB3 300 px, synthetic pretraining, website-balanced", "b0bal_synth": "EfficientNetB0 website-balanced"}


def load_ft(folder: Path, track: str, variant: str, tr: pd.DataFrame, te: pd.DataFrame):
    oof, test = folder / f"oof_{track}_{variant}.npy", folder / f"test_{track}_{variant}.npy"
    if not (oof.exists() and test.exists()):
        return None
    pos_tr = pd.Series(np.arange(len(np.load(folder / f"rows_{track}_train.npy"))), index=np.load(folder / f"rows_{track}_train.npy"))
    pos_te = pd.Series(np.arange(len(np.load(folder / f"rows_{track}_test.npy"))), index=np.load(folder / f"rows_{track}_test.npy"))
    return np.load(oof)[pos_tr.loc[tr.index].to_numpy()], np.load(test)[pos_te.loc[te.index].to_numpy()]


def teacher_facts(df: pd.DataFrame, E: np.ndarray, HF: np.ndarray, track: str) -> tuple[np.ndarray, dict]:
    """Student = ridge regression embedding → Haiku's facts. Out-of-fold on the track's training charts, a model on all
    of them for its test charts. Haiku's answers on test charts are never used."""
    tr = np.flatnonzero(df[track].eq("train").to_numpy())
    te = np.flatnonzero(df[track].eq("test").to_numpy())
    folds = df[f"{track}_fold"].to_numpy()[tr]
    keep = HF[tr].std(0) > 0
    PF = np.zeros((len(df), int(keep.sum())), np.float32)

    def fit(a, b):
        sc = StandardScaler().fit(E[a])
        m = Ridge(alpha=30.0).fit(sc.transform(E[a]), HF[a][:, keep])
        return m.predict(sc.transform(E[b]))
    for k in range(5):
        PF[tr[folds == k]] = fit(tr[folds != k], tr[folds == k])
    PF[te] = fit(tr, te)
    quality = {}  # how well the student copies the teacher, out of fold, binary facts only
    for j, col in enumerate(np.flatnonzero(keep)):
        y = HF[tr, col]
        if set(np.unique(y)) <= {0.0, 1.0} and 0 < y.mean() < 1:
            quality[int(col)] = float(roc_auc_score(y, PF[tr, j]))
    return PF, quality


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    df = pd.read_parquet(DATA / "charts.parquet").reset_index(drop=True)
    df["dup"] = true_duplicates(df, np.load(DATA / "emb" / "clip_b32.npy"))
    bank = {}
    for n in ("siglip_so400m", "clip_l336"):
        v = np.load(DATA / "emb" / f"{n}.npy").astype(np.float32)
        bank[n] = PCA(256, random_state=SEED).fit(v).transform(v).astype(np.float32)
    E = np.hstack([bank["siglip_so400m"], bank["clip_l336"]])
    HF, HP = haiku(df)
    tag = f"_{os.environ['RUN_TAG']}" if os.getenv("RUN_TAG") else ""  # DROP_LABELS runs: ladder_v1_drop3.json, data/ft_drop3/ …
    ladder = json.loads((ROOT / "reports" / f"ladder_v1{tag}.json").read_text())
    out = {"started": pd.Timestamp.now(tz="UTC").isoformat(), "tracks": {}}
    for track in ("t1", "t2"):
        tr, te = df[df[track].eq("train")], df[df[track].eq("test")]
        P, R = {}, {}

        def record(name, oof, test):
            th = thresholds(tr, oof)
            ev = evaluate(tr, oof, th)
            P[name], R[name] = (oof, test, th), selection_score(ev)
            evt = evaluate(te, test, th)
            log.info("%s %-62s test: caught@10%%FA %.3f  top-2 %.3f  ROC %.3f", track, name,
                     evt["binary"]["recall_at_10pct_false_alarms"], evt["hit_at_2"], evt["binary"]["roc_auc"])

        e1 = run(df, E, track)
        noisy = noisy_labels(df, track, e1[0])
        record("E14b embedding model (curated)", *run(df, E, track, curate=True, drop=noisy))
        cnns = {v: load_ft(DATA / f"ft{tag}", track, v, tr, te) for v in FT}
        cnns = {v: x for v, x in cnns.items() if x is not None}
        for v, x in cnns.items():
            record(f"E8 fine-tuned {FT[v]}", *x)
        best_cnn = max((k for k in P if k.startswith("E8")), key=lambda k: R[k])
        record("E15 best pure ML: stack (E14b + CNN)", *stack(df, track, [P["E14b embedding model (curated)"][:2], P[best_cnn][:2]]))
        record("E17 Haiku zero-shot", HP[tr.index], HP[te.index])
        record("E18 embedding + Haiku facts", *run(df, E, track, extra=HF))
        record("E19 stack with the LLM", *stack(df, track, [P[k][:2] for k in ("E14b embedding model (curated)", best_cnn, "E17 Haiku zero-shot", "E18 embedding + Haiku facts")]))
        # Haiku as teacher
        PF, quality = teacher_facts(df, E, HF, track)
        record("E20 embedding + facts learned from Haiku (no LLM at serving)", *run(df, E, track, extra=PF))
        pure = ["E14b embedding model (curated)", best_cnn, "E20 embedding + facts learned from Haiku (no LLM at serving)"]
        record("E21 pure ML stack + Haiku as teacher", *stack(df, track, [P[k][:2] for k in pure]))
        # SigLIP fine-tuned on GPU (t2), when the pod's files are there
        sig = load_ft(DATA / f"ft_next{tag}", track, "siglip_imagenet", tr, te)
        if sig is not None:
            record("E22 SigLIP so400m fine-tuned (GPU)", *sig)
            record("E23 pure ML stack + teacher + fine-tuned SigLIP", *stack(df, track, [P[k][:2] for k in pure + ["E22 SigLIP so400m fine-tuned (GPU)"]]))
        crops = [DATA / "emb_crops" / f"siglip_so400m_q{q}.npy" for q in range(4)]
        if all(c.exists() for c in crops):  # zoomed views: frozen SigLIP on 4 full-resolution quadrants (real charts)
            real = np.flatnonzero(df.source.eq("real").to_numpy())
            Z = np.zeros((len(df), 4 * 64), np.float32)
            for q, c in enumerate(crops):
                v = np.load(c).astype(np.float32)
                Z[real, q * 64:(q + 1) * 64] = PCA(64, random_state=SEED).fit_transform(v)
            record("E26 embedding + zoomed views (4 quadrants)", *run(df, np.hstack([E, Z]), track))
            members = pure + (["E22 SigLIP so400m fine-tuned (GPU)"] if sig is not None else []) + ["E26 embedding + zoomed views (4 quadrants)"]
            record("E27 pure ML stack + everything", *stack(df, track, [P[k][:2] for k in members]))
        ocr = DATA / "ocr" / "axis_features.npy"
        if ocr.exists():
            A = np.load(ocr).astype(np.float32)
            record("E24a embedding + OCR axis reading (no LLM anywhere)", *run(df, E, track, extra=A))
            record("E24 embedding + teacher facts + OCR axis reading", *run(df, E, track, extra=np.hstack([PF, A])))
            members = pure + (["E22 SigLIP so400m fine-tuned (GPU)"] if sig is not None else []) + ["E24 embedding + teacher facts + OCR axis reading"]
            record("E25 pure ML stack + teacher + OCR" + (" + SigLIP" if sig is not None else ""), *stack(df, track, [P[k][:2] for k in members]))
        # test table + paired comparisons against the current best pure ML (E15) and the stack with the LLM (E19)
        res = {"best_cnn": best_cnn, "teacher_student_roc_by_fact_column": quality, "test": {}, "paired": {}}
        for k, (oof, test, th) in P.items():
            evt = evaluate(te, test, th)
            res["test"][k] = {"caught_at_10pct_false_alarms": evt["binary"]["recall_at_10pct_false_alarms"], "top2": evt["hit_at_2"],
                              "roc": evt["binary"]["roc_auc"], "reddit_roc": evt["inside_website"].get("reddit", {}).get("roc_auc"),
                              "macro_f1": evt["binary"]["macro_f1"]}
        for new in [k for k in P if k.split(" ")[0] in ("E20", "E21", "E22", "E23", "E24", "E25", "E26", "E27")]:
            for base in ("E15 best pure ML: stack (E14b + CNN)", "E19 stack with the LLM"):
                res["paired"][f"{new} vs {base}"] = {m: paired_diff_ci(te, P[new][1], P[new][2], P[base][1], P[base][2], COMPARE[m])
                                                     for m in ("recall_at_10pct_false_alarms", "hit_at_2", "binary_roc_auc", "reddit_roc_auc")}
        # sanity: the rebuilt E15 / E19 against the ladder's numbers
        lt = ladder["tracks"][track]["test"]
        e15 = next((v for k, v in lt.items() if k.startswith("E15")), None)
        e19 = next((v for k, v in lt.items() if k.startswith("E19")), None)
        res["check_vs_ladder"] = {"E15": [res["test"]["E15 best pure ML: stack (E14b + CNN)"]["caught_at_10pct_false_alarms"], e15 and e15["binary"]["recall_at_10pct_false_alarms"]],
                                  "E19": [res["test"]["E19 stack with the LLM"]["caught_at_10pct_false_alarms"], e19 and e19["binary"]["recall_at_10pct_false_alarms"]]}
        log.info("%s check vs ladder: %s", track, res["check_vs_ladder"])
        out["tracks"][track] = res
    out["seconds"] = time.perf_counter() - t0
    (ROOT / "reports" / f"next_steps{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    for track, res in out["tracks"].items():
        print(f"\n{track}")
        for k, v in res["test"].items():
            print(f"  {k:66s} caught {v['caught_at_10pct_false_alarms']:.3f}  top-2 {v['top2']:.3f}  ROC {v['roc']:.3f}")
        for k, v in res["paired"].items():
            print(f"  {k}: " + ", ".join(f"{m} {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" for m, d in v.items()))


if __name__ == "__main__":
    main()
