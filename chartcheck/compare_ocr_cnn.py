"""Does reading the text help the network? Every OCR run against its own baseline, same test charts, paired 95% intervals.

  EfficientNetB0, ImageNet start (data/ft_ocr/, runpod/run_ocr_cnn.sh), seeds 42 and 7:
      image only · + 12 OCR rule features (OCR=1) · + OCR box set (boxes) · + boxes with text and attention (layout)
      → each OCR mode vs image only with the SAME seed; image only seed 42 vs seed 7 = the noise any change must beat
  EfficientNetB0 pretrained on synthetic charts (runpod/run_ocr_pretrain.sh): boxes / layout + axis head vs image only
  Fine-tuned SigLIP (runpod/run_ocr_siglip.sh): OCR=1 / boxes / layout vs the image-only SigLIP in data/ft_next/

    uv run python -m chartcheck.compare_ocr_cnn        → reports/ocr_cnn.{json,md}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from chartcheck.ml_logic.data import DATA, ROOT
from chartcheck.ml_logic.metrics import COMPARE, evaluate, paired_diff_ci, thresholds

log = logging.getLogger("compare_ocr_cnn")
FT, SIG = DATA / "ft_ocr", DATA / "ft_next"
ISSUES = ["truncated axis", "inconsistent tick intervals", "inverted axis", "inappropriate item order",
          "inappropriate use of pie chart", "dual axis", "3d", "misrepresentation"]
MODE = {"1": "+ 12 OCR rule features", "boxes": "+ OCR box set", "layout": "+ OCR boxes with text, attention"}


def load(folder: Path, track: str, stem: str, tr: pd.DataFrame, te: pd.DataFrame):
    oof, test = folder / f"oof_{track}_{stem}.npy", folder / f"test_{track}_{stem}.npy"
    if not (oof.exists() and test.exists()):
        return None
    pos_tr = pd.Series(np.arange(len(np.load(folder / f"rows_{track}_train.npy"))), index=np.load(folder / f"rows_{track}_train.npy"))
    pos_te = pd.Series(np.arange(len(np.load(folder / f"rows_{track}_test.npy"))), index=np.load(folder / f"rows_{track}_test.npy"))
    o, t = np.load(oof)[pos_tr.loc[tr.index].to_numpy()], np.load(test)[pos_te.loc[te.index].to_numpy()]
    return o, t, thresholds(tr, o)


def models() -> list[tuple[str, Path, str]]:
    out = [(f"EfficientNetB0 image only, seed {s}", FT, f"ocr0_s{s}_imagenet") for s in (42, 7)]
    out += [(f"EfficientNetB0 {MODE[m]}, seed {s}", FT, f"ocr{m}_s{s}_imagenet") for m in MODE for s in (42, 7)]
    out += [("EfficientNetB0 synthetic-pretrained, image only", FT, "ocr0_s42_synth")]
    out += [(f"EfficientNetB0 synthetic-pretrained {MODE[m]} + axis head", FT, f"ocr{m}_aux_s42_synth") for m in ("boxes", "layout")]
    out += [("SigLIP fine-tuned, image only", SIG, "siglip_imagenet")]
    out += [(f"SigLIP fine-tuned {MODE[m]}", FT, f"ocr{m}_siglip_imagenet") for m in MODE]
    return out


def pairs() -> list[tuple[str, str]]:
    b0 = lambda m, s: f"EfficientNetB0 {MODE[m]}, seed {s}" if m != "0" else f"EfficientNetB0 image only, seed {s}"  # noqa: E731
    out = [(b0("0", 42), b0("0", 7))]  # noise: same model, other seed
    out += [(b0(m, s), b0("0", s)) for m in MODE for s in (42, 7)]
    out += [(f"EfficientNetB0 synthetic-pretrained {MODE[m]} + axis head", "EfficientNetB0 synthetic-pretrained, image only") for m in ("boxes", "layout")]
    out += [(f"SigLIP fine-tuned {MODE[m]}", "SigLIP fine-tuned, image only") for m in MODE]
    return out


def mark(c: dict) -> str:
    return "✅" if c["beats"] else ("🔻" if c["ci95"][1] < 0 else "➖")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = pd.read_parquet(DATA / "charts.parquet")
    out, md = {}, ["# Does reading the text help the network?", "",
                   "Test charts only. Caught = misleading charts flagged at 10% false warnings; Hit@2 = one of the 2 named issues",
                   "is right; per issue: PR-AUC. Paired 95% interval of the difference (300 resamples): ✅ above 0, 🔻 below, ➖ noise.", ""]
    for track in ("t1", "t2"):
        tr, te = df[df[track].eq("train")], df[df[track].eq("test")]
        runs = {name: r for name, folder, stem in models() if (r := load(folder, track, stem, tr, te)) is not None}
        res = {"test": {}, "paired": {}}
        md += [f"## Track {track[1]} ({len(tr)} training / {len(te)} test charts)", "",
               "| model | caught | Hit@2 | " + " | ".join(ISSUES) + " |", "|---" * (3 + len(ISSUES)) + "|"]
        for name, (o, t, th) in runs.items():
            ev = evaluate(te, t, th)
            res["test"][name] = {"caught": ev["binary"]["recall_at_10pct_false_alarms"], "hit_at_2": ev["hit_at_2"],
                                 "roc": ev["binary"]["roc_auc"], **{f"pr_auc {i}": ev["labels"][i]["pr_auc"] for i in ISSUES}}
            r = res["test"][name]
            md.append(f"| {name} | {100 * r['caught']:.1f}% | {100 * r['hit_at_2']:.1f}% | " + " | ".join(f"{r[f'pr_auc {i}']:.2f}" for i in ISSUES) + " |")
        md += ["", "| change | caught | Hit@2 |", "|---|---|---|"]
        for a, b in pairs():
            if a in runs and b in runs:
                c = {k: paired_diff_ci(te, runs[a][1], runs[a][2], runs[b][1], runs[b][2], COMPARE[k]) for k in ("recall_at_10pct_false_alarms", "hit_at_2")}
                res["paired"][f"{a} vs {b}"] = c
                cell = lambda k: f"{100 * c[k]['diff']:+.1f} [{100 * c[k]['ci95'][0]:+.1f}, {100 * c[k]['ci95'][1]:+.1f}] {mark(c[k])}"  # noqa: E731
                md.append(f"| {a} vs {b} | {cell('recall_at_10pct_false_alarms')} | {cell('hit_at_2')} |")
        md.append("")
        out[track] = res
    (ROOT / "reports" / "ocr_cnn.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "reports" / "ocr_cnn.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
