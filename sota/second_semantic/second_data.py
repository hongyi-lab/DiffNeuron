"""SECOND semantic class labels for the semantic-change row of Table 1 (Section 4.2).

The image pairs are the SECOND items of run_visual.py (items_second_cal and
items_second_test). This module adds the six semantic class labels of those
items, in the same order.

Layout, under $DIFFNEURON_ROOT/data/SECOND/{train,test}:
  T1/, T2/        512 x 512 RGB image pairs; T1 is the reference A, T2 the observation B
  GT_T1/, GT_T2/  512 x 512 semantic labels with ids 0..6, same file names as T1/
  GT_CD/          512 x 512 binary change mask in {0, 255} (binary row, run_visual.py)

Class ids: 0 no change or unlabeled, 1 tree, 2 non-vegetated surface,
3 low vegetation, 4 water, 5 building, 6 playground.

The target mask of class c is (GT_T1 == c) | (GT_T2 == c). SECOND labels are
zero outside the change region, so this mask covers changed pixels only. It is
converted to token labels on the 32 x 32 grid and pixel labels on the
256 x 256 grid with the transform of run_visual.load_mask: nearest resize,
then the maximum within each block. The module is imported by run_second.py.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "main"))
import run_visual as R  # noqa: E402

CLASS_ID = {"building": 5, "tree": 1, "water": 4, "lowveg": 3, "surface": 2, "playground": 6}
CLASS_ORDER = ["building", "tree", "water", "lowveg", "surface", "playground"]


def semantic_paths(it):
    """GT_T1 and GT_T2 files of one run_visual SECOND item."""
    split_dir = os.path.dirname(os.path.dirname(it["a"]))
    name = os.path.basename(it["a"])
    return f"{split_dir}/GT_T1/{name}", f"{split_dir}/GT_T2/{name}"


def load_semantic(p):
    """[H, W] uint8 class ids."""
    return np.asarray(Image.open(p).convert("L"), dtype=np.uint8)


def grid_labels(mask):
    """Token labels [NTOK] int8 and pixel labels [PIX, PIX] uint8 of a boolean mask.

    Same transform as run_visual.load_mask (no crop): nearest resize, then the
    maximum within each block.
    """
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    a = np.asarray(im.resize((R.PIX * 2, R.PIX * 2), Image.NEAREST)) > 0
    pix = a.reshape(R.PIX, 2, R.PIX, 2).max(axis=(1, 3)).astype(np.uint8)
    b = np.asarray(im.resize((R.GRID * 8, R.GRID * 8), Image.NEAREST)) > 0
    tok = b.reshape(R.GRID, 8, R.GRID, 8).max(axis=(1, 3)).reshape(-1).astype(np.int8)
    return tok, pix


def class_labels(items):
    """Labels of every class for the items in order.

    Returns token labels y [classes, items, NTOK] int8 and pixel labels
    ypix [classes, items, PIX, PIX] uint8, classes in CLASS_ORDER.
    """
    y = np.zeros((len(CLASS_ORDER), len(items), R.NTOK), np.int8)
    ypix = np.zeros((len(CLASS_ORDER), len(items), R.PIX, R.PIX), np.uint8)
    for i, it in enumerate(items):
        p1, p2 = semantic_paths(it)
        s1, s2 = load_semantic(p1), load_semantic(p2)
        for c, cls in enumerate(CLASS_ORDER):
            y[c, i], ypix[c, i] = grid_labels((s1 == CLASS_ID[cls]) | (s2 == CLASS_ID[cls]))
    return y, ypix
