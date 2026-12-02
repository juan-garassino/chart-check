"""Dataset v3: a stronger model (Claude Sonnet 5.5) settles the training charts where Haiku and the dataset label disagree.

Candidates (training rows of either track only; test labels are never touched):
  - labelled misleading, Haiku says clean with P(misleading) <= 0.15
  - labelled clean, Haiku says misleading with P >= 0.8
  - both misleading, but Haiku's issues share nothing with the labels (P >= 0.8)
The reviewer sees the image, the dataset's labels and the definitions (not Haiku's answer, not the website). It changes
a label only when the image clearly shows it is wrong. Output: data/curation_v3/review_sonnet.csv (same columns as the
hand reviews), then `python -m chartcheck.curate --version v3` builds data/charts_v3.parquet.

    uv run python -m chartcheck.review_llm --limit 10   # try a few first
    uv run python -m chartcheck.review_llm
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import anthropic
import numpy as np
import pandas as pd

from chartcheck.ml_logic.data import DATA
from chartcheck.ml_logic.data import ALL_LABELS as LABELS
from chartcheck.vlm import SYSTEM as DEFINITIONS

MODEL = "claude-sonnet-5-5"
PRICE_IN, PRICE_OUT = 2 / 1e6, 10 / 1e6  # $ per token (claude-api skill, 2026-11-28)
OUT = DATA / "curation_v3" / "review_sonnet.csv"
CACHE = DATA / "curation_v3" / "sonnet.jsonl"
log = logging.getLogger("review_llm")

SYSTEM = DEFINITIONS.replace("You review charts for misleading design. You see one chart image. Report what you see, then judge.",
                             "You check the labels of a dataset of charts annotated for misleading design. You see one chart and its labels.") + """
Decide whether the labels are right:
- keep: the labels are right, or you are not sure (annotators sometimes knew the data behind the chart: give them the benefit of the doubt)
- add: the labels are right but miss an issue you can clearly see (new_labels = only the issues to add)
- relabel: a label is clearly wrong; new_labels = the full correct set of issues
- not_misleading: the chart clearly has none of the issues (new_labels empty)
- not_a_chart: the image is not a chart (a placeholder, an error page, a photo)"""

SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["keep", "add", "relabel", "not_misleading", "not_a_chart"]},
        "new_labels": {"type": "array", "items": {"type": "string", "enum": LABELS}},
        "reason": {"type": "string"},
    },
    "required": ["decision", "new_labels", "reason"],
    "additionalProperties": False,
}


def candidates() -> pd.DataFrame:
    h = pd.DataFrame([json.loads(line) for line in (DATA / "vlm" / "haiku.jsonl").read_text().splitlines()])
    a = pd.json_normalize(h.answer).assign(key=h.key)[["key", "misleading", "issues", "confidence"]]
    df = pd.read_parquet(DATA / "charts.parquet")
    df = df[df.source.eq("real")].merge(a.rename(columns={"misleading": "h_mis", "issues": "h_iss", "confidence": "p"}), on="key")
    df = df[df.t1.eq("train") | df.t2.eq("train")]
    lab = df.labels.apply(lambda x: set(x) if x is not None else set())
    no_overlap = np.array([len(i) > 0 and not (l & set(i)) for l, i in zip(lab, df.h_iss)])
    pick = ((df.misleading.eq(1) & df.p.le(0.15)) | (df.misleading.eq(0) & df.p.ge(0.8))
            | (df.misleading.eq(1) & df.h_mis & df.p.ge(0.8) & no_overlap))
    reviewed = set()
    for f in glob.glob(str(DATA / "curation" / "review_*.csv")):
        reviewed |= set(pd.read_csv(f).key)
    return df[pick & ~df.key.isin(reviewed)]  # the hand reviews already settled those


def ask(client: anthropic.Anthropic, key: str, labels: list[str]) -> dict:
    data = base64.standard_b64encode((DATA / "img" / f"{key}.jpg").read_bytes()).decode()
    shown = ", ".join(labels) if labels else "none (labelled as not misleading)"
    try:
        r = client.messages.create(
            model=MODEL, max_tokens=8000, system=SYSTEM,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                {"type": "text", "text": f"Dataset labels for this chart: {shown}. Are they right? reason: at most 30 words."}]}])
    except anthropic.APIStatusError as e:
        return {"key": key, "error": f"status {e.status_code}"}
    except anthropic.APIConnectionError:
        return {"key": key, "error": "connection"}
    usage = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
    text = next((b.text for b in r.content if b.type == "text"), "")
    if r.stop_reason == "refusal":
        return {"key": key, "error": "refusal", "usage": usage}
    try:
        return {"key": key, "answer": json.loads(text), "usage": usage}
    except json.JSONDecodeError:
        return {"key": key, "error": f"bad_json ({r.stop_reason})", "usage": usage}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cand = candidates()
    CACHE.parent.mkdir(exist_ok=True)
    done = {json.loads(line)["key"]: json.loads(line) for line in CACHE.read_text().splitlines()} if CACHE.exists() else {}
    todo = cand[~cand.key.isin(done)].head(a.limit)
    log.info("%d candidates, %d to ask (%d cached)", len(cand), len(todo), len(done))
    client = anthropic.Anthropic(max_retries=4)
    tok = {"in": 0, "out": 0, "errors": 0}
    with ThreadPoolExecutor(a.workers) as pool, CACHE.open("a") as f:
        for row in pool.map(lambda kv: ask(client, kv[0], list(kv[1]) if kv[1] is not None else []), zip(todo.key, todo.labels)):
            tok["in"] += row.get("usage", {}).get("in", 0)
            tok["out"] += row.get("usage", {}).get("out", 0)
            if "answer" in row:
                f.write(json.dumps(row) + "\n")
                done[row["key"]] = row
            else:
                tok["errors"] += 1
                log.warning("%s: %s", row["key"], row["error"])
    log.info("asked %d: tokens in %d out %d, $%.2f, errors %d", len(todo), tok["in"], tok["out"],
             tok["in"] * PRICE_IN + tok["out"] * PRICE_OUT, tok["errors"])
    rows = []
    for k in cand.key:
        if k not in done:
            continue
        ans = done[k]["answer"]
        dec = {"not_misleading": "relabel"}.get(ans["decision"], ans["decision"])  # relabel to an empty set = clean
        rows.append({"key": k, "decision": dec, "new_labels": ";".join(ans["new_labels"]) if dec in ("add", "relabel") else "",
                     "reason": f"[sonnet: {ans['decision']}] {ans['reason']}"})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.reason.str.extract(r"\[sonnet: (\w+)\]")[0].value_counts().to_string())


if __name__ == "__main__":
    main()
