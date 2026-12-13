"""MVTec-AD and VisA file lists for the industrial comparison (Section 4.2, Table 2).

For every category this module lists the normal training images, whose
per-token mean activation is the reference A, and the test images with their
labels and anomaly masks, which are the observations B. It is imported by
run_industrial.py.

Layouts, under $DIFFNEURON_ROOT/data:
  MVTec-AD/<category>/train/good/*.png                  normal training images
  MVTec-AD/<category>/test/<defect or good>/*.png       test images
  MVTec-AD/<category>/ground_truth/<defect>/<stem>_mask.png
  VisA/split_csv/1cls.csv                               object, split, label, image, mask
"""
from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
DATA = f"{ROOT}/data"

IMG_EXTS = (".png", ".jpg", ".PNG", ".JPG")
DATASETS = {
    "mvtec": dict(root=Path(f"{DATA}/MVTec-AD"), name="MVTec-AD", layout="mvtec"),
    "visa": dict(root=Path(f"{DATA}/VisA"), name="VisA", layout="visa",
                 csv=Path(f"{DATA}/VisA/split_csv/1cls.csv")),
}


@lru_cache(maxsize=None)
def _visa_rows(ds: str) -> tuple:
    """Rows of VisA split_csv/1cls.csv (object, split, label, image, mask)."""
    with open(DATASETS[ds]["csv"], newline="") as f:
        return tuple(dict(r) for r in csv.DictReader(f))


def list_categories(ds: str) -> list[str]:
    s = DATASETS[ds]
    if not s["root"].exists():
        raise FileNotFoundError(f"{s['root']} (place {s['name']} there)")
    if s["layout"] == "visa":
        return sorted({r["object"] for r in _visa_rows(ds)})
    return sorted(p.name for p in s["root"].iterdir()
                  if p.is_dir() and (p / "train" / "good").exists())


def _imgs(d: Path) -> list[Path]:
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix in IMG_EXTS)


def normal_refs(ds: str, cat: str) -> list[Path]:
    """All normal training images of a category."""
    s = DATASETS[ds]
    if s["layout"] == "visa":
        pool = sorted(s["root"] / r["image"] for r in _visa_rows(ds)
                      if r["object"] == cat and r["split"] == "train" and r["label"] == "normal")
    else:
        pool = _imgs(s["root"] / cat / "train" / "good")
    if not pool:
        raise FileNotFoundError(f"no normal training images for {cat}")
    return pool


def test_items(ds: str, cat: str) -> list[dict]:
    """Test images of a category as {img, label (0 normal / 1 anomalous), mask or None}."""
    s = DATASETS[ds]
    if s["layout"] == "visa":
        items = []
        for r in _visa_rows(ds):
            if r["object"] != cat or r["split"] != "test":
                continue
            anom = r["label"] == "anomaly"
            mask = s["root"] / r["mask"] if (anom and r.get("mask")) else None
            items.append({"img": s["root"] / r["image"], "label": 1 if anom else 0, "mask": mask})
        return items
    test_dir = s["root"] / cat / "test"
    gt_dir = s["root"] / cat / "ground_truth"
    items = []
    for sub in sorted(p.name for p in test_dir.iterdir() if p.is_dir()):
        for img in _imgs(test_dir / sub):
            if sub == "good":
                items.append({"img": img, "label": 0, "mask": None})
            else:
                m = gt_dir / sub / f"{img.stem}_mask.png"
                if not m.exists():
                    cand = list((gt_dir / sub).glob(f"{img.stem}*"))
                    m = cand[0] if cand else None
                items.append({"img": img, "label": 1, "mask": m})
    return items
