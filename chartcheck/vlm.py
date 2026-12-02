"""Claude Haiku 5.5 as a vision model on every real chart: chart facts (features) + its own zero-shot verdict.

It sees only the standardised image (no website, no file name). Structured output (JSON schema). Cached per chart in
data/vlm/haiku.jsonl, so a rerun only asks for what is missing. Cost is printed from the API's usage numbers.

    uv run python -m chartcheck.vlm --limit 20      # try a few first
    uv run python -m chartcheck.vlm                 # all real charts (about 2,600 calls)
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import pandas as pd

from chartcheck.ml_logic.data import DATA
from chartcheck.ml_logic.data import ALL_LABELS as LABELS

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6  # $ per token, prompts under 100K tokens (claude-api skill, 2026-11-03)
OUT = DATA / "vlm" / "haiku.jsonl"
log = logging.getLogger("vlm")
lock = threading.Lock()

SYSTEM = """You review charts for misleading design. You see one chart image. Report what you see, then judge.
Definitions of the possible issues:
- misrepresentation: sizes, lengths or areas do not match the values they show
- 3d: 3D effects that distort how big parts look
- truncated axis: a value axis that does not start at zero where it should (bars especially), exaggerating differences
- inappropriate use of pie chart: parts that don't add up to a whole, too many slices, or comparison across pies
- inconsistent tick intervals: axis ticks that are not evenly spaced in value
- dual axis: two y-axes that suggest a relation between series
- inconsistent binning size: groups or bins of different widths
- discretized continuous variable: a continuous variable cut into classes that change the picture (maps especially)
- inappropriate use of line chart: a line connecting values that are not a continuous series
- inappropriate item order: an order of items that hides or invents a trend
- inverted axis: an axis that runs in the unexpected direction
- inappropriate axis range: an axis range that squashes or stretches the variation
Only report an issue you can see in the image. Many charts have no issue."""

SCHEMA = {
    "type": "object",
    "properties": {
        "chart_type": {"type": "string", "enum": ["bar", "line", "pie", "scatter", "map", "area", "table", "other"]},
        "is_3d": {"type": "boolean"},
        "has_two_y_axes": {"type": "boolean"},
        "y_axis_starts_at_zero": {"type": "string", "enum": ["yes", "no", "no_value_axis", "unclear"]},
        "y_axis_inverted": {"type": "boolean"},
        "uneven_tick_intervals": {"type": "boolean"},
        "pie_parts_sum_to_100": {"type": "string", "enum": ["yes", "no", "not_a_pie", "unclear"]},
        "number_of_categories": {"type": "integer"},
        "misleading": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string", "enum": LABELS}},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["chart_type", "is_3d", "has_two_y_axes", "y_axis_starts_at_zero", "y_axis_inverted", "uneven_tick_intervals",
                 "pie_parts_sum_to_100", "number_of_categories", "misleading", "issues", "confidence", "reason"],
    "additionalProperties": False,
}


def ask(client: anthropic.Anthropic, key: str) -> dict:
    data = base64.standard_b64encode((DATA / "img" / f"{key}.jpg").read_bytes()).decode()
    try:
        r = client.messages.create(
            model=MODEL, max_tokens=2000, system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                {"type": "text", "text": "Describe this chart's design with the schema. confidence = how sure you are it is misleading (0-1). reason: at most 25 words."}]}])
    except anthropic.BadRequestError as e:
        return {"key": key, "error": f"bad_request: {e.message[:200]}"}
    except anthropic.APIStatusError as e:
        return {"key": key, "error": f"status {e.status_code}"}
    except anthropic.APIConnectionError:
        return {"key": key, "error": "connection"}
    usage = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
    if r.stop_reason == "refusal":
        return {"key": key, "error": "refusal", "usage": usage}
    text = next((b.text for b in r.content if b.type == "text"), "")
    try:
        return {"key": key, "answer": json.loads(text), "usage": usage}
    except json.JSONDecodeError:
        return {"key": key, "error": f"bad_json ({r.stop_reason})", "usage": usage}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    df = pd.read_parquet(DATA / "charts.parquet")
    keys = df[df.source == "real"].key.tolist()
    OUT.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["key"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    todo = [k for k in keys if k not in done][: a.limit]
    log.info("%d charts to ask (%d cached)", len(todo), len(done))
    client = anthropic.Anthropic(max_retries=4)
    cost = {"in": 0, "out": 0, "errors": 0}
    with ThreadPoolExecutor(a.workers) as pool, OUT.open("a") as f:
        for i, row in enumerate(pool.map(lambda k: ask(client, k), todo), 1):
            if "answer" in row:  # errors are not cached, so a rerun retries them
                with lock:
                    f.write(json.dumps(row) + "\n")
            else:
                cost["errors"] += 1
            cost["in"] += row.get("usage", {}).get("in", 0)
            cost["out"] += row.get("usage", {}).get("out", 0)
            if i % 200 == 0 or i == len(todo):
                log.info("%d/%d  tokens in %d out %d  $%.3f  errors %d", i, len(todo), cost["in"], cost["out"],
                         cost["in"] * PRICE_IN + cost["out"] * PRICE_OUT, cost["errors"])


if __name__ == "__main__":
    main()
