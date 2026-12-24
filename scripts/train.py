"""Train (or resume) the road-damage detector described in train_config.yaml.

Used both from the terminal (``python scripts/train.py``) and by Notebook 02, so there
is exactly one training implementation in the project.

* A finished run is never repeated unless ``--force`` is given.
* An interrupted run continues from its last checkpoint.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(root: Path = PROJECT_ROOT) -> dict:
    """Read the training hyper-parameters shared by the script and the notebook."""
    return yaml.safe_load((root / "train_config.yaml").read_text(encoding="utf-8"))


def verify_dataset(data_yaml: Path) -> dict[str, int]:
    """Check that every image has a label file. Raise instead of training on partial data.

    Ultralytics treats an image without a label file as background, so missing labels
    would silently teach the network that damaged roads are undamaged.
    """
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not (Path(cfg["path"]) / "labels" / "d40_corrected.json").exists():
        raise RuntimeError("The pothole labels have not been repaired. Run: python scripts/fix_labels.py")
    counts = {}
    for key in ("train", "val", "test"):
        img_root = Path(cfg["path"]) / cfg[key]
        lbl_root = Path(str(img_root).replace("images", "labels"))
        images = {p.relative_to(img_root).with_suffix("") for p in img_root.rglob("*.jpg")}
        labels = {p.relative_to(lbl_root).with_suffix("") for p in lbl_root.rglob("*.txt")}
        missing = images - labels
        if not images or missing:
            raise RuntimeError(f"Split '{key}': {len(images)} images, {len(missing)} without a label file. "
                               "Run Notebook 01 to complete the dataset before training.")
        counts[key] = len(images)
    return counts


def keep_awake(enabled: bool) -> None:
    """Ask Windows not to sleep while this process trains (no system setting is changed)."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if enabled else 0x80000000)


def is_finished(checkpoint: Path) -> bool:
    """Ultralytics resets the stored epoch to -1 once a run has ended normally."""
    return torch.load(checkpoint, map_location="cpu", weights_only=False).get("epoch", 0) == -1


def active_hours(history: pd.DataFrame) -> float:
    """Estimate training time as median epoch time x epochs, so laptop sleep is not counted."""
    epoch_seconds = history["time"].diff().fillna(history["time"])
    return round(float(epoch_seconds.median()) * len(history) / 3600, 2)


def run_training(root: Path = PROJECT_ROOT, force: bool = False) -> Path:
    """Train, resume, or reuse the configured run. Returns the run directory."""
    cfg = load_config(root)
    name, weights = cfg.pop("name"), cfg.pop("model")
    run_dir = root / "results" / "runs" / name
    status_path = run_dir / "training_status.json"
    last = run_dir / "weights" / "last.pt"

    if status_path.exists() and not force:
        print(f"Run '{name}' is already complete - reusing {run_dir}")
        return run_dir

    print("Dataset check:", verify_dataset(root / "data.yaml"))
    device = 0 if torch.cuda.is_available() else "cpu"
    keep_awake(True)
    try:
        if last.exists() and not force and is_finished(last):
            print("Training already finished; only the status file was missing.")
        elif last.exists() and not force:
            print(f"Resuming interrupted run from {last}")
            YOLO(str(last)).train(resume=True, workers=cfg["workers"])
        else:
            YOLO(weights).train(data=str(root / "data.yaml"), device=device, project=str(run_dir.parent),
                                name=name, exist_ok=True, plots=True, **cfg)
    finally:
        keep_awake(False)

    (root / "models").mkdir(exist_ok=True)
    for ckpt in ("best.pt", "last.pt"):
        shutil.copy2(run_dir / "weights" / ckpt, root / "models" / ckpt)

    history = pd.read_csv(run_dir / "results.csv")
    history.columns = history.columns.str.strip()
    status = {
        "status": "completed",
        "run": name,
        "model": weights,
        "epochs_completed": int(history["epoch"].max()),
        "best_epoch": int(history.loc[history["metrics/mAP50-95(B)"].idxmax(), "epoch"]),
        "training_hours": active_hours(history),
        "wall_clock_hours_including_pauses": round(float(history["time"].max()) / 3600, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "config": cfg,
    }
    text = json.dumps(status, indent=2)
    status_path.write_text(text, encoding="utf-8")
    reports = root / "results" / "evaluation_reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "training_status.json").write_text(text, encoding="utf-8")
    print(text)
    return run_dir


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this file
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="retrain even if the run is complete")
    run_training(force=parser.parse_args().force)
