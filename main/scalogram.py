"""Morlet scalograms for the sample-level inputs (Section 4.1).

Audio recordings and ECG beats are turned into 2D time-frequency images before
they enter the frozen image backbone. Both use an analytic Morlet continuous
wavelet transform computed in the Fourier domain, log compression and
per-sample min-max scaling to [0, 1]:
  audio_scalogram  16 kHz waveform -> [128 scales, 224 time bins]
  ecg_scalogram    one ECG5000 beat (140 samples) -> [96 scales, 140 samples]

The images are resized to 224 x 224 by audio_data.py (audio) and by the
extractor in run_audio_ecg.py (ECG).

Only numpy is required.
"""
from __future__ import annotations

import numpy as np

AUDIO_SR = 16000
# Audio: 128 centre frequencies, geometric in [50, 8000] Hz, w0 = 6,
# block-averaged to 224 time bins.
AUDIO_CWT = dict(n_scales=128, fmin_hz=50.0, fmax_hz=8000.0, w0=6.0, time_bins=224)
# ECG: 96 scales, geometric in [2, 64] samples, w0 = 6. ECG5000 beats are
# length-normalized, so the transform is defined in samples, not in Hz.
ECG_CWT = dict(n_scales=96, s_min=2.0, s_max=64.0, w0=6.0)


def _norm01(m):
    lo, hi = float(m.min()), float(m.max())
    return ((m - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def _downsample_time(m, n_time):
    """[F, N] -> [F, n_time] by block means along time."""
    F, N = m.shape
    step = max(1, N // n_time)
    return m[:, :step * n_time].reshape(F, n_time, step).mean(axis=2)


def audio_scalogram(x):
    """Waveform [N] at AUDIO_SR -> log Morlet magnitude in [0, 1], [128, 224].

    Rows run from low to high frequency.
    """
    cfg = AUDIO_CWT
    x = x - x.mean()
    N = len(x)
    Xf = np.fft.fft(x)
    freqs = np.fft.fftfreq(N, d=1.0 / AUDIO_SR)
    pos = freqs > 0
    fp = freqs[pos]
    cf = np.geomspace(cfg["fmin_hz"], cfg["fmax_hz"], cfg["n_scales"])
    w0 = cfg["w0"]
    out = np.empty((cfg["n_scales"], cfg["time_bins"]), dtype=np.float32)
    for s0 in range(0, cfg["n_scales"], 32):           # 32 scales at a time bounds memory
        s1 = min(cfg["n_scales"], s0 + 32)
        psi_pos = np.exp(-0.5 * (w0 * (fp[None, :] / cf[s0:s1, None] - 1.0)) ** 2)
        full = np.zeros((s1 - s0, N))
        full[:, pos] = psi_pos
        coef = np.fft.ifft(Xf[None, :] * full, axis=1)
        mag = np.abs(coef).astype(np.float32)
        out[s0:s1] = _downsample_time(mag, cfg["time_bins"])
    return _norm01(np.log(out + 1e-6).astype(np.float32))


def ecg_scalogram(x):
    """ECG beat [N] -> log Morlet magnitude in [0, 1], [96, N].

    The beat is z-normalized first. Rows run from small to large scale.
    """
    cfg = ECG_CWT
    x = x.astype(np.float64)
    x = (x - x.mean()) / (x.std() + 1e-6)
    N = len(x)
    Xf = np.fft.fft(x)
    freqs = np.fft.fftfreq(N)                          # cycles per sample
    pos = freqs > 0
    fp = freqs[pos]
    scales = np.geomspace(cfg["s_min"], cfg["s_max"], cfg["n_scales"])
    fc = cfg["w0"] / (2 * np.pi * scales)              # centre frequency of each scale
    psi = np.exp(-0.5 * (cfg["w0"] * (fp[None, :] / fc[:, None] - 1.0)) ** 2)
    full = np.zeros((cfg["n_scales"], N))
    full[:, pos] = psi
    coef = np.fft.ifft(Xf[None, :] * full, axis=1)
    mag = np.abs(coef).astype(np.float32)
    return _norm01(np.log(mag + 1e-6))
