"""ECG5000 beats for sample-level anomaly detection (Section 4.1).

Class 1 of ECG5000 is normal; every other class is anomalous. Only beat-level
labels exist. The normal beats of the official training split form the
reference pool (run_audio_ecg.py averages the activations of up to 256 of
them), and the official test split is capped at about max_test beats while
keeping its normal/anomaly ratio. Reference beats never enter the test pool.

Inputs, under $DIFFNEURON_ROOT/data/ecg5000 (UCR archive files):
  ECG5000_TRAIN.txt, ECG5000_TEST.txt   one beat per row: label, then 140 samples

Usage (from Python):
  from ecg_data import beats
  train_normal, test_beats, test_is_anom = beats("ecg5000", 2000)
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
DATA = f"{ROOT}/data"


def _strat_cap(idx, anom_of_idx, max_test, total_anom, rng):
    """Keep about max_test indices with the normal/anomaly ratio of the dataset."""
    if not max_test or max_test >= len(idx):
        return idx
    keep = []
    for lab in (0, 1):
        sub = idx[anom_of_idx == lab]; rng.shuffle(sub)
        n = max(1, int(round(max_test * (total_anom[lab] / total_anom.sum()))))
        keep.extend(sub[:n].tolist())
    return np.array(sorted(keep))


def beats(dataset="ecg5000", max_test=2500, seed=0):
    """Return (normal training beats, test beats, test anomaly labels)."""
    if dataset != "ecg5000":
        raise ValueError(dataset)
    rng = np.random.RandomState(seed)
    tr = np.loadtxt(f"{DATA}/ecg5000/ECG5000_TRAIN.txt").astype(np.float32)
    te = np.loadtxt(f"{DATA}/ecg5000/ECG5000_TEST.txt").astype(np.float32)
    train_normal = tr[tr[:, 0].astype(int) == 1][:, 1:]
    X = te[:, 1:]; A = (te[:, 0].astype(int) != 1).astype(np.uint8)
    idx = np.arange(len(X))
    idx = _strat_cap(idx, A, max_test, np.array([(A == 0).sum(), (A == 1).sum()]), rng)
    return train_normal, X[idx], A[idx]
