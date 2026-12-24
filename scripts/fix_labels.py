"""Repair the pothole class of the Hugging Face export ``ilyes2027/RDD2022``.

Problem: in that export, class 3 is called "pothole" (D40) but holds the other RDD2022 codes
(D44/D43 worn road markings, D50 manholes, repairs, ...). The 6,544 real D40 boxes were dropped.
Classes 0-2 (D00, D10, D20) are correct.

Repair: class 0-2 lines are kept exactly as they are, class 3 lines are removed, and the D40 boxes
from the authors' official release (Figshare, doi:10.6084/m9.figshare.21431547) are written as class 3.
Images and the train/valid/test split do not change. The export's own labels are kept in
``data/labels_hf_original``.

    python scripts/fix_labels.py
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MARKER = "d40_corrected.json"  # written last, so it only exists after a complete repair


def fix_labels(root: Path = PROJECT_ROOT) -> dict:
    """Create corrected labels once; later calls only return the saved summary."""
    data = root / "dataset" / "RDD2022" / "data"
    labels, original = data / "labels", data / "labels_hf_original"
    marker = labels / MARKER
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))

    with gzip.open(root / "scripts" / "official_d40_boxes.json.gz", "rt", encoding="utf-8") as fh:
        potholes = json.load(fh)  # {image name: [[x_center, y_center, width, height], ...]}
    if not original.exists():
        labels.rename(original)

    counts = {split: Counter() for split in ("train", "valid", "test")}
    removed, used = 0, set()
    for split, counter in counts.items():
        for src in (original / split).rglob("*.txt"):
            lines = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
            keep = [ln for ln in lines if ln.split()[0] != "3"]
            removed += len(lines) - len(keep)
            if src.stem in potholes:
                used.add(src.stem)
                keep += ["3 " + " ".join(f"{v:.6f}" for v in box) for box in potholes[src.stem]]
            counter.update(int(ln.split()[0]) for ln in keep)
            dst = labels / src.relative_to(original)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
    if used != set(potholes):
        raise RuntimeError(f"{len(set(potholes) - used)} images with potholes are missing from the dataset.")

    summary = {"removed_wrong_class3_boxes": removed,
               "added_official_d40_boxes": sum(map(len, potholes.values())),
               "boxes_per_split": {s: {str(k): c[k] for k in range(4)} for s, c in counts.items()}}
    marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(fix_labels(), indent=2))
