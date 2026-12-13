"""DCASE 2025 Task 2 recordings and their Morlet scalogram images (Section 4.1).

For each machine type the script converts every normal training clip and every
labeled test clip to a Morlet scalogram (scalogram.audio_scalogram), resizes it
bilinearly to 224 x 224 and stores the images as fp16. run_audio_ecg.py reads
these images; it builds a missing file on first use.

Inputs, under $DIFFNEURON_ROOT/data/dcase2025t2/raw/<machine>/ (development set):
  train/section_00_<domain>_train_normal_<idx>_<attr>.wav   normal clips
  test/section_00_<domain>_test_<label>_<idx>_<attr>.wav    normal and anomalous clips

Outputs, under $DIFFNEURON_ROOT/cache/audio_scalograms:
  repimg_<machine>_cwt_morlet.pt  dict with
    train_img     fp16 [N_train, 224, 224] in [0, 1], sorted file order
    test_img      fp16 [N_test, 224, 224] in [0, 1], sorted file order
    test_domain   "source" or "target" per test clip
    test_is_anom  uint8 label per test clip

Usage:
  DIFFNEURON_ROOT=/path/to/root python main/audio_data.py
  python main/audio_data.py --machines valve bearing
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scalogram import AUDIO_SR, audio_scalogram  # noqa: E402

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
DCASE_ROOT = Path(f"{ROOT}/data/dcase2025t2/raw")
CACHE_DIR = Path(f"{ROOT}/cache/audio_scalograms")
SIDE = 224
MACHINES = ["bearing", "fan", "gearbox", "slider", "ToyCar", "ToyTrain", "valve"]

# section_<NN>_<domain>_<split>_<label>_<idx>_<attr>.wav
_NAME = re.compile(
    r"section_(?P<sec>\d+)_(?P<domain>\w+?)_(?P<split>train|test)_"
    r"(?P<label>normal|anomaly)_(?P<idx>\d+)")


def _parse(path):
    m = _NAME.search(path.name)
    if not m:
        raise ValueError(f"unparseable DCASE file name: {path.name}")
    d = m.groupdict()
    return {"path": path, "section": d["sec"], "domain": d["domain"],
            "split": d["split"], "label": d["label"],
            "is_anom": int(d["label"] == "anomaly")}


def train_normals(machine):
    """Normal training clips of one machine type, sorted by file name."""
    return [_parse(p) for p in sorted((DCASE_ROOT / machine / "train").glob("*.wav"))]


def test_items(machine):
    """Labeled test clips (normal and anomalous, source and target domain)."""
    return [_parse(p) for p in sorted((DCASE_ROOT / machine / "test").glob("*.wav"))]


def read_wav(path):
    sr, x = wavfile.read(str(path))
    if sr != AUDIO_SR:
        raise ValueError(f"{path}: expected {AUDIO_SR} Hz, got {sr}")
    x = x.astype(np.float32)
    if np.abs(x).max() > 1.5:
        x = x / 32768.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


def clip_to_image(path):
    """wav file -> [128, 224] scalogram in [0, 1]."""
    return audio_scalogram(read_wav(path))


def resize01(m):
    """[F, T] map in [0, 1] -> fp16 [SIDE, SIDE] by bilinear resizing."""
    t = torch.from_numpy(m)[None, None].float()
    t = Fnn.interpolate(t, size=(SIDE, SIDE), mode="bilinear", align_corners=False)
    return t.squeeze(0).squeeze(0).half()


def _img_stack(items, desc):
    out = []
    for i, it in enumerate(items):
        out.append(resize01(clip_to_image(it["path"])))
        if (i + 1) % 200 == 0:
            print(f"  {desc}: {i+1}/{len(items)}", flush=True)
    return torch.stack(out, 0) if out else torch.empty(0, SIDE, SIDE)


def repimg_path(machine):
    return CACHE_DIR / f"repimg_{machine}_cwt_morlet.pt"


def cache_repimg(machine, force=False):
    """Write the scalogram images of one machine type and return the file path."""
    cp = repimg_path(machine)
    if cp.exists() and not force:
        return cp
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr = train_normals(machine)
    te = test_items(machine)
    if not tr or not te:
        raise FileNotFoundError(f"no DCASE clips for {machine} under {DCASE_ROOT}")
    t0 = time.time()
    train_img = _img_stack(tr, f"{machine} train")
    test_img = _img_stack(te, f"{machine} test")
    payload = {"machine": machine, "train_img": train_img, "test_img": test_img,
               "test_domain": [it["domain"] for it in te],
               "test_is_anom": torch.tensor([it["is_anom"] for it in te], dtype=torch.uint8)}
    torch.save(payload, cp)
    print(f"  wrote {cp.name}: train {tuple(train_img.shape)}, test {tuple(test_img.shape)} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", nargs="*", default=MACHINES, choices=MACHINES)
    ap.add_argument("--force", action="store_true", help="rebuild existing files")
    args = ap.parse_args()
    for m in args.machines:
        cache_repimg(m, args.force)


if __name__ == "__main__":
    main()
