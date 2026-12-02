"""GPU-pod job: read one shard of the charts with RapidOCR (chartcheck/ocr.py run_shard) → /out/ocr_shard_<k>.npz.

    env SHARD=k NSHARDS=n [OCR_CUDA=1] [OCR_SYNTH=6000]; data: charts.tar + raw_ocr.tar (the images of ocr.py --tar-list)
"""
from __future__ import annotations

import os
import subprocess
import sys


def opencv_ok() -> bool:
    return subprocess.run([sys.executable, "-c", "import cv2"], capture_output=True).returncode == 0


if __name__ == "__main__":
    if not opencv_ok():  # bare containers lack libGL: swap in the headless OpenCV build (same API, no GUI libraries)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "opencv-python"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "opencv-python-headless"], check=True)
    if os.getenv("OCR_CUDA") == "1":
        import onnxruntime
        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            print("no CUDA provider in onnxruntime: CPU processes instead", flush=True)
            os.environ["OCR_CUDA"] = "0"
    from chartcheck import ocr
    ocr.OCR_CUDA = os.getenv("OCR_CUDA") == "1"
    ocr.main()
