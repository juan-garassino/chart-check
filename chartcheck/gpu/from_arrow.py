"""GPU job: train from the Arrow datasets only (data/arrow from arrow.tar, no charts.tar). Rebuilds charts.parquet +
img/ from the Arrow files, then runs the usual fine-tuning (chartcheck.gpu.finetune, same env variables).

    launch.py start --job chartcheck.gpu.from_arrow --data arrow.tar --pip "... datasets" --env VARIANTS=imagenet TRACKS=t1 ...
"""
from __future__ import annotations

import logging
from pathlib import Path

from chartcheck.arrow_to_files import rebuild

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    assert not Path("data/charts.parquet").exists(), "charts.parquet present: this job must start from the Arrow files only"
    df = rebuild(Path("data/arrow"), Path("data"))
    logging.getLogger("from_arrow").info("%d charts rebuilt from data/arrow", len(df))
    from chartcheck.gpu import finetune
    finetune.main()
