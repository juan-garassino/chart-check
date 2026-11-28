"""Download every Misviz chart (2,604 real) and a sample of Misviz-synth (images + axis metadata). UKP Lab, CC BY-SA 4.0.

The images are not ours (the paper: "we do not hold the rights"): keep them private, academic use only.
File names in the label files contain the answer: they only locate files and are never used as a feature.
"""
from __future__ import annotations

import io
import json
import logging
import os
import random
import tarfile
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).parent
DATA = ROOT / "data"
NANO = ROOT.parent.parent / "nano-projects" / "07-chart-check" / "data"  # earlier downloads, reused when present
RAW = "https://raw.githubusercontent.com/UKPLab/acl2026-misviz/main/data"
BITS = "https://tudatalib.ulb.tu-darmstadt.de/server/api/core/bitstreams"
PARTS = ["00590ca3-9680-4790-a877-3523eaf3d65d", "9a29f057-02db-454c-a773-986cba3a7957", "5f6474f8-ba11-44a4-b1a5-4e4d6b9efea6",
         "c3551979-d077-48c6-8d99-e2a38c40776d", "19bcb35e-8965-4f51-b801-b821e85799e2", "3fd25fb1-c28e-42c0-b66c-8e7743b88e0d"]
SIZES = [1_048_576_000] * 5 + [54_590_630]
PER_LABEL, CLEAN = 800, 3000
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; chartcheck teaching project)"}
Image.MAX_IMAGE_PIXELS = 80_000_000
log = logging.getLogger("get_data")


def parse(x):
    return literal_eval(x) if isinstance(x, str) else x


def labels(name: str) -> list[dict]:
    path = DATA / f"{name}.json"
    if not path.exists():
        r = requests.get(f"{RAW}/{name}/{name}.json", timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return json.loads(path.read_text(encoding="utf8"))


def real_image(i: int, rec: dict) -> bool:
    out = DATA / "raw" / "real" / f"{i:04d}.png"
    if out.exists():
        return True
    old = NANO / "real" / f"{i:04d}.png"
    if old.exists():
        os.link(old, out)
        return True
    for url in (rec["image_url"], rec["wayback_image_url"]):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            if len(r.content) > 30_000_000:
                continue
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            im.thumbnail((1600, 1600))
            im.save(out)
            return True
        except Exception:  # dead link, a page instead of an image, a broken file: try the archived copy
            continue
    return False


def synth_sample(records: list[dict]) -> list[int]:
    """Train: up to PER_LABEL charts per label + CLEAN clean ones. The synthetic val split: whole (for checks)."""
    rng, pick = random.Random(42), set()
    train = [i for i, r in enumerate(records) if r["split"].startswith("train")]
    rng.shuffle(train)
    labs = sorted({m for r in records for m in parse(r["misleader"])})
    for lab in labs:
        pick.update([i for i in train if lab in records[i]["misleader"]][:PER_LABEL])
    pick.update([i for i in train if parse(records[i]["misleader"]) == []][:CLEAN])
    return sorted(pick | {i for i, r in enumerate(records) if r["split"] == "val"})


def parts_ready() -> Path:
    for k, (bit, size) in enumerate(zip(PARTS, SIZES), 1):
        part = DATA / f"data.7z.{k:03d}"
        if part.exists() and part.stat().st_size == size:
            continue
        if (NANO / part.name).exists() and (NANO / part.name).stat().st_size == size:
            part.unlink(missing_ok=True)
            os.link(NANO / part.name, part)
            continue
        with requests.get(f"{BITS}/{bit}/content", stream=True, timeout=120) as r:
            r.raise_for_status()
            with part.with_suffix(".tmp").open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        part.with_suffix(".tmp").rename(part)
    return DATA / "data.7z"


def synth_files(records: list[dict]) -> None:
    import multivolumefile
    import py7zr
    sample = synth_sample(records)
    want = {Path(records[i][k]).name for i in sample for k in ("image_path", "axis_data_path")}
    out = DATA / "raw" / "synth"
    if want <= {p.name for p in out.iterdir()}:
        return
    inner = DATA / "unpacked" / "data" / "misviz_synth" / "vis_output.tar.gz"
    if not inner.exists():
        with multivolumefile.open(parts_ready(), "rb") as vol, py7zr.SevenZipFile(vol, "r") as z:
            z.extract(path=DATA / "unpacked", targets=["data/misviz_synth/vis_output.tar.gz"])
    with tarfile.open(inner, "r|gz") as tar:  # one pass from start to end, keep only the sample
        for m in tar:
            name = Path(m.name).name
            if m.isfile() and name in want:
                (out / name).write_bytes(tar.extractfile(m).read())
                want.discard(name)
                if not want:
                    break
    log.info("synthetic files missing from the archive: %d", len(want))
    (DATA / "synth_sample.json").write_text(json.dumps(sample))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for d in ("raw/real", "raw/synth"):
        (DATA / d).mkdir(parents=True, exist_ok=True)
    real = labels("misviz")
    with ThreadPoolExecutor(8) as pool:
        ok = list(pool.map(lambda t: real_image(*t), enumerate(real)))
    log.info("real images: %d of %d", sum(ok), len(real))
    synth_files(labels("misviz_synth"))
    log.info("synthetic files: %d", sum(1 for _ in (DATA / "raw" / "synth").iterdir()))


if __name__ == "__main__":
    main()
