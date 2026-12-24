"""Run notebooks 01, 02 and 03 in order and save their outputs.

    python scripts/run_notebooks.py          # run now
    python scripts/run_notebooks.py --wait   # wait until training has finished, then run
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ["01_Dataset_Exploration_and_Preprocessing", "02_YOLO_Model_Training",
             "03_Model_Evaluation_and_Prediction"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    if os.name == "nt":  # keep Windows awake only while this script runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if parser.parse_args().wait:
        name = yaml.safe_load((ROOT / "train_config.yaml").read_text(encoding="utf-8"))["name"]
        status = ROOT / "results" / "runs" / name / "training_status.json"
        deadline = time.time() + 5 * 3600
        while not status.exists():
            if time.time() > deadline:
                sys.exit("Training did not finish within 5 hours. Run: python scripts/train.py")
            time.sleep(20)
        time.sleep(30)  # let the training process release its memory
    env = {**os.environ, "JUPYTER_PREFER_ENV_PATH": "1", "PYTHONUTF8": "1"}
    failed = []
    for nb in NOTEBOOKS:
        start = time.time()
        code = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                               "--ExecutePreprocessor.timeout=3600", "--ExecutePreprocessor.kernel_name=python3",
                               str(ROOT / "notebooks" / f"{nb}.ipynb")], env=env).returncode
        print(f"== {nb}: {'OK' if code == 0 else 'FAILED'} ({time.time() - start:.0f} s)", flush=True)
        if code:
            failed.append(nb)
    sys.exit(f"Failed: {failed}" if failed else 0)
