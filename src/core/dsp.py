"""Digital Signal Processing utilities for EEG epochs.

Defaults target India's 50 Hz mains frequency with zero-phase filtering
(``scipy.signal.filtfilt``) and Nyquist limit guards.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch

DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

_EPS = 1e-12


def _integrate_psd(psd: np.ndarray, freqs: np.ndarray) -> float:
    """Integrate PSD over frequency using NumPy 2.x ``trapezoid`` with fallback."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(psd, freqs))
    return float(np.trapz(psd, freqs))  # pragma: no cover


def clean_epochs(
    epochs: np.ndarray,
    fs: float,
    l_freq: float | None = 1.0,
    h_freq: float | None = 45.0,
    notch_freq: float | None = 50.0,
    notch_q: float = 30.0,
    filter_order: int = 4,
) -> np.ndarray:
    """Apply zero-phase bandpass and 50 Hz notch filtering to EEG epochs.

    Parameters
    ----------
    epochs:
        Array of shape ``(n_epochs, n_channels, n_times)`` or ``(n_channels, n_times)``.
    fs:
        Sampling frequency in Hz.
    l_freq:
        Low cutoff frequency in Hz (default 1.0 Hz).
    h_freq:
        High cutoff frequency in Hz (default 45.0 Hz).
    notch_freq:
        Powerline notch frequency in Hz (default 50.0 Hz for India). Skipped if
        at or above Nyquist.
    notch_q:
        Quality factor for ``iirnotch``.
    filter_order:
        Butterworth filter order.

    Returns
    -------
    np.ndarray
        Filtered signal array with the same shape as ``epochs``.
    """
    if fs <= 0:
        raise ValueError(f"Sampling frequency fs must be positive, got {fs}.")

    data = np.asarray(epochs, dtype=float).copy()
    if data.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D epochs array, got shape {data.shape}.")

    # Replace non-finite values before filtering to prevent NaN propagation.
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    nyquist = 0.5 * fs
    n_times = data.shape[-1]
    min_padlen = 3 * (2 * filter_order + 1)

    if n_times <= min_padlen:
        return data

    # Guard bandpass limits against Nyquist.
    low = float(l_freq) if l_freq is not None and l_freq > 0 else None
    high = float(h_freq) if h_freq is not None and h_freq > 0 else None

    if high is not None and high >= nyquist:
        high = nyquist * 0.98
    if low is not None and low >= nyquist:
        low = None

    if low is not None and high is not None and low < high:
        b_bp, a_bp = butter(filter_order, [low / nyquist, high / nyquist], btype="bandpass")
        data = filtfilt(b_bp, a_bp, data, axis=-1)
    elif low is not None:
        b_hp, a_hp = butter(filter_order, low / nyquist, btype="highpass")
        data = filtfilt(b_hp, a_hp, data, axis=-1)
    elif high is not None:
        b_lp, a_lp = butter(filter_order, high / nyquist, btype="lowpass")
        data = filtfilt(b_lp, a_lp, data, axis=-1)

    # Apply 50 Hz notch only when strictly below Nyquist.
    if notch_freq is not None and 0.0 < notch_freq < nyquist * 0.99:
        b_n, a_n = iirnotch(w0=notch_freq, Q=notch_q, fs=fs)
        data = filtfilt(b_n, a_n, data, axis=-1)

    return data


def differential_entropy(signal: np.ndarray) -> float:
    """Compute Gaussian Differential Entropy ``0.5 * log(2 * pi * e * var)``."""
    var = float(np.var(signal))
    return float(0.5 * np.log(2.0 * np.pi * np.e * max(var, _EPS)))


def bandpower_and_de(
    epoch: np.ndarray,
    fs: float,
    bands: Mapping[str, tuple[float, float]] | None = None,
    nperseg: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compute Welch PSD bandpower and Differential Entropy proxy for a single 1D channel epoch.

    Parameters
    ----------
    epoch:
        1D array of shape ``(n_times,)``.
    fs:
        Sampling frequency in Hz.
    bands:
        Mapping of band name to ``(f_low, f_high)`` in Hz.
    nperseg:
        Segment length for Welch's method.

    Returns
    -------
    dict
        ``{"bandpower": {band: val}, "de": {band: val}, "signal_de": {"broadband": val}}``
    """
    sig = np.asarray(epoch, dtype=float)
    if sig.ndim != 1:
        raise ValueError(f"Expected 1D channel epoch, got shape {sig.shape}.")
    if sig.size < 4:
        raise ValueError(f"Epoch is too short for Welch PSD: {sig.size} samples.")

    if not np.all(np.isfinite(sig)):
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)

    resolved_bands = dict(bands or DEFAULT_BANDS)
    seg_len = min(sig.size, nperseg if nperseg is not None else min(256, max(16, sig.size)))
    freqs, psd = welch(sig, fs=fs, nperseg=seg_len)
    nyquist = 0.5 * fs

    bandpower: dict[str, float] = {}
    de_values: dict[str, float] = {}

    for band_name, (f_lo, f_hi) in resolved_bands.items():
        if f_lo >= nyquist:
            power = 0.0
        else:
            f_hi_clamped = min(f_hi, nyquist)
            mask = (freqs >= f_lo) & (freqs <= f_hi_clamped)
            if np.count_nonzero(mask) >= 2:
                power = max(_integrate_psd(psd[mask], freqs[mask]), 0.0)
            elif np.count_nonzero(mask) == 1:
                df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
                power = max(float(psd[mask][0] * df), 0.0)
            else:
                power = 0.0

        bandpower[band_name] = float(power)
        de_values[band_name] = float(0.5 * np.log(2.0 * np.pi * np.e * max(power, _EPS)))

    return {
        "bandpower": bandpower,
        "de": de_values,
        "signal_de": {"broadband": differential_entropy(sig)},
    }
