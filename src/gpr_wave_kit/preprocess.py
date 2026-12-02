"""Classical Ground-Penetrating Radar (GPR) preprocessing and F-K spectral analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from gpr_wave_kit.data import BScan

_DB_PER_NEPER = 20.0 * float(np.log10(np.e))


@dataclass(frozen=True)
class FKSpectrum:
    """2D Frequency-Wavenumber (F-K) spectrum of a B-scan.

    Attributes
    ----------
    freqs_hz:
        1D non-negative frequency axis in Hz (length ``nf``).
    wavenumbers_m_inv:
        1D shifted spatial wavenumber axis in cycles/m (length ``nk``).
    spectrum:
        Complex 2D F-K spectrum of shape ``(nf, nk)``.
    """

    freqs_hz: NDArray[np.float64]
    wavenumbers_m_inv: NDArray[np.float64]
    spectrum: NDArray[np.complex128]

    @property
    def amplitude(self) -> NDArray[np.float64]:
        """Magnitude spectrum ``|S(f, k)|``."""
        return np.abs(self.spectrum).astype(np.float64)

    def amplitude_db(self, *, floor_db: float = -80.0, eps: float = 1e-12) -> NDArray[np.float64]:
        """Normalized amplitude spectrum in decibels (peak = 0 dB)."""
        if not np.isfinite(floor_db) or floor_db >= 0.0:
            raise ValueError(f"floor_db must be a finite negative float, got {floor_db}.")
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be a finite positive float, got {eps}.")

        amp = self.amplitude
        peak = float(np.max(amp))
        if peak <= 0.0:
            return np.full_like(amp, fill_value=floor_db, dtype=np.float64)
        db = 20.0 * np.log10(np.maximum(amp / peak, eps))
        return np.maximum(db, floor_db)


def _with_history(bscan: BScan, step: dict[str, Any]) -> dict[str, Any]:
    meta = dict(bscan.metadata)
    existing = meta.get("history", [])
    history = list(existing) if isinstance(existing, list) else [existing]
    history.append(step)
    meta["history"] = history
    return meta


def dewow(bscan: BScan, window_samples: int | None = None) -> BScan:
    """Remove DC offset or low-frequency 'wow' drift independently along each trace.

    Parameters
    ----------
    bscan:
        Input 2D :class:`BScan`.
    window_samples:
        Moving-average window length in time samples. If ``None``, subtract the
        global mean of each trace (pure DC removal).

    Returns
    -------
    BScan
        New B-scan with low-frequency drift removed.
    """
    if window_samples is None:
        trend = np.mean(bscan.data, axis=0, keepdims=True)
    else:
        if window_samples < 2 or window_samples > bscan.nt:
            raise ValueError(
                f"window_samples must satisfy 2 <= window_samples <= nt ({bscan.nt}), "
                f"got {window_samples}."
            )
        trend = uniform_filter1d(bscan.data, size=window_samples, axis=0, mode="nearest")

    return BScan(
        data=bscan.data - trend,
        dt=bscan.dt,
        dx=bscan.dx,
        t0=bscan.t0,
        x0=bscan.x0,
        metadata=_with_history(bscan, {"op": "dewow", "window_samples": window_samples}),
    )


def time_zero_shift(
    bscan: BScan,
    shift_s: float | None = None,
    *,
    threshold_ratio: float = 0.1,
    mode: Literal["trim", "metadata"] = "trim",
) -> BScan:
    """Align the fast-time origin (time zero) manually or via first-break detection.

    Parameters
    ----------
    bscan:
        Input 2D :class:`BScan`.
    shift_s:
        Physical time (in seconds, on ``bscan.time_s``) to become the new ``t = 0``.
        If ``None``, automatically picked as the first sample where the cross-trace
        mean absolute amplitude reaches ``threshold_ratio`` of its peak.
    threshold_ratio:
        Relative amplitude threshold in ``(0, 1]`` used only when ``shift_s is None``.
    mode:
        - ``"trim"`` (default): crop samples preceding time zero and set ``t0 = 0.0``.
        - ``"metadata"``: preserve all samples and shift ``t0`` by ``-shift_s``.

    Returns
    -------
    BScan
        Time-zero aligned B-scan.
    """
    if mode not in ("trim", "metadata"):
        raise ValueError(f"mode must be 'trim' or 'metadata', got {mode!r}.")

    if shift_s is None:
        if not np.isfinite(threshold_ratio) or not (0.0 < threshold_ratio <= 1.0):
            raise ValueError(f"threshold_ratio must lie in (0, 1], got {threshold_ratio}.")
        mean_abs = np.mean(np.abs(bscan.data), axis=1)
        peak = float(np.max(mean_abs))
        if peak <= 0.0:
            raise ValueError("Cannot auto-detect time zero on an all-zero BScan.")
        first_idx = int(np.argmax(mean_abs >= threshold_ratio * peak))
        picked_s = float(bscan.time_s[first_idx])
    else:
        if not np.isfinite(shift_s):
            raise ValueError(f"shift_s must be finite, got {shift_s}.")
        picked_s = float(shift_s)

    if mode == "metadata":
        return BScan(
            data=bscan.data.copy(),
            dt=bscan.dt,
            dx=bscan.dx,
            t0=bscan.t0 - picked_s,
            x0=bscan.x0,
            metadata=_with_history(
                bscan,
                {"op": "time_zero_shift", "shift_s": picked_s, "mode": mode},
            ),
        )

    crop_idx = int(round((picked_s - bscan.t0) / bscan.dt))
    if crop_idx < 0 or crop_idx > bscan.nt - 2:
        raise ValueError(
            f"shift_s={picked_s} maps to crop index {crop_idx}, which must satisfy "
            f"0 <= crop_idx <= nt - 2 ({bscan.nt - 2}) in 'trim' mode."
        )

    return BScan(
        data=bscan.data[crop_idx:, :].copy(),
        dt=bscan.dt,
        dx=bscan.dx,
        t0=0.0,
        x0=bscan.x0,
        metadata=_with_history(
            bscan,
            {
                "op": "time_zero_shift",
                "shift_s": picked_s,
                "crop_idx": crop_idx,
                "mode": mode,
            },
        ),
    )


def bandpass_filter(
    bscan: BScan,
    low_hz: float,
    high_hz: float,
    *,
    order: int = 4,
) -> BScan:
    """Apply a zero-phase Butterworth bandpass filter along fast time (axis 0).

    Parameters
    ----------
    bscan:
        Input 2D :class:`BScan`.
    low_hz, high_hz:
        Lower and upper cutoff frequencies in Hz satisfying
        ``0 < low_hz < high_hz < 1 / (2 * dt)``.
    order:
        Butterworth filter order (``>= 1``).

    Returns
    -------
    BScan
        Zero-phase bandpass-filtered B-scan.
    """
    nyquist = 0.5 / bscan.dt
    if not np.isfinite(low_hz) or not np.isfinite(high_hz):
        raise ValueError(f"low_hz and high_hz must be finite, got ({low_hz}, {high_hz}).")
    if not (0.0 < low_hz < high_hz < nyquist):
        raise ValueError(
            f"Cutoff frequencies must satisfy 0 < low_hz < high_hz < Nyquist ({nyquist:.3e} Hz), "
            f"got low_hz={low_hz:.3e}, high_hz={high_hz:.3e}."
        )
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}.")

    sos = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
    filtered = np.asarray(sosfiltfilt(sos, bscan.data, axis=0), dtype=np.float64)

    return BScan(
        data=filtered,
        dt=bscan.dt,
        dx=bscan.dx,
        t0=bscan.t0,
        x0=bscan.x0,
        metadata=_with_history(
            bscan,
            {
                "op": "bandpass_filter",
                "low_hz": float(low_hz),
                "high_hz": float(high_hz),
                "order": int(order),
            },
        ),
    )


def sec_gain(
    bscan: BScan,
    *,
    alpha_db_m: float = 0.0,
    velocity: float = 0.168e9,
    spreading_power: float = 1.0,
    t_start_s: float = 0.0,
    t_ref_s: float | None = None,
    max_gain: float = 1e3,
) -> BScan:
    """Apply Spreading and Exponential Compensation (SEC) gain.

    The time-varying gain applied to each trace is:

    ``g(t) = min(max(t_eff / t_ref, 1)^p * exp(alpha_np * velocity * t_eff), max_gain)``

    where ``p = spreading_power``, ``t_eff = max(t - t_start_s, 0)``, and
    ``alpha_np = alpha_db_m / (20 * log10(e))`` is the amplitude attenuation coefficient
    in Np/m along the two-way propagation path ``d_two_way = velocity * t_eff``.

    Parameters
    ----------
    bscan:
        Input 2D :class:`BScan`.
    alpha_db_m:
        Amplitude attenuation rate in dB/m (non-negative).
    velocity:
        Electromagnetic wave speed in m/s (strictly positive).
    spreading_power:
        Geometric spreading exponent (``0.0`` disables spreading compensation).
    t_start_s:
        Onset time in seconds below which gain stays clamped at ``1.0``.
    t_ref_s:
        Reference time scale for geometric spreading (defaults to ``bscan.dt``).
    max_gain:
        Upper ceiling on gain multiplier (must be ``>= 1.0``).

    Returns
    -------
    BScan
        Gain-compensated B-scan.
    """
    if not np.isfinite(alpha_db_m) or alpha_db_m < 0.0:
        raise ValueError(f"alpha_db_m must be finite and >= 0, got {alpha_db_m}.")
    if not np.isfinite(velocity) or velocity <= 0.0:
        raise ValueError(f"velocity must be finite and > 0 (m/s), got {velocity}.")
    if not np.isfinite(spreading_power) or spreading_power < 0.0:
        raise ValueError(f"spreading_power must be finite and >= 0, got {spreading_power}.")
    if not np.isfinite(t_start_s):
        raise ValueError(f"t_start_s must be finite, got {t_start_s}.")
    ref = bscan.dt if t_ref_s is None else float(t_ref_s)
    if not np.isfinite(ref) or ref <= 0.0:
        raise ValueError(f"t_ref_s must be finite and > 0, got {ref}.")
    if not np.isfinite(max_gain) or max_gain < 1.0:
        raise ValueError(f"max_gain must be finite and >= 1.0, got {max_gain}.")

    t_eff = np.maximum(bscan.time_s - float(t_start_s), 0.0)
    if spreading_power == 0.0:
        geom = np.ones_like(t_eff)
    else:
        geom = np.maximum(t_eff / ref, 1.0) ** float(spreading_power)

    alpha_np_m = float(alpha_db_m) / _DB_PER_NEPER
    exponent = np.minimum(alpha_np_m * float(velocity) * t_eff, float(np.log(max_gain)) + 10.0)
    gain = np.minimum(geom * np.exp(exponent), float(max_gain))

    return BScan(
        data=bscan.data * gain[:, np.newaxis],
        dt=bscan.dt,
        dx=bscan.dx,
        t0=bscan.t0,
        x0=bscan.x0,
        metadata=_with_history(
            bscan,
            {
                "op": "sec_gain",
                "alpha_db_m": float(alpha_db_m),
                "velocity": float(velocity),
                "spreading_power": float(spreading_power),
                "t_start_s": float(t_start_s),
                "t_ref_s": ref,
                "max_gain": float(max_gain),
            },
        ),
    )


def agc_gain(
    bscan: BScan,
    window_samples: int,
    *,
    eps: float = 1e-12,
) -> BScan:
    """Apply Automatic Gain Control (AGC) using a centered sliding RMS envelope.

    Parameters
    ----------
    bscan:
        Input 2D :class:`BScan`.
    window_samples:
        Sliding RMS window length in time samples (``1 <= window_samples <= nt``).
    eps:
        Small positive floor added in quadrature to prevent division by zero.

    Returns
    -------
    BScan
        AGC-normalized B-scan.
    """
    if window_samples < 1 or window_samples > bscan.nt:
        raise ValueError(
            f"window_samples must satisfy 1 <= window_samples <= nt ({bscan.nt}), "
            f"got {window_samples}."
        )
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be a finite positive float, got {eps}.")

    # Use subtraction-free non-negative summation instead of running-sum filters
    # to avoid IEEE-754 catastrophic cancellation across high-dynamic-range traces.
    pad_before = (window_samples - 1) // 2
    pad_after = window_samples - 1 - pad_before
    sq_padded = np.pad(bscan.data**2, ((pad_before, pad_after), (0, 0)), mode="edge")
    acc = np.zeros_like(bscan.data, dtype=np.float64)
    for offset in range(window_samples):
        acc += sq_padded[offset : offset + bscan.nt, :]
    mean_sq = acc / float(window_samples)
    rms = np.sqrt(mean_sq + float(eps) ** 2)

    return BScan(
        data=bscan.data / rms,
        dt=bscan.dt,
        dx=bscan.dx,
        t0=bscan.t0,
        x0=bscan.x0,
        metadata=_with_history(
            bscan,
            {"op": "agc_gain", "window_samples": int(window_samples), "eps": float(eps)},
        ),
    )


def fk_spectrum(
    bscan: BScan,
    *,
    pad_t: int | None = None,
    pad_x: int | None = None,
) -> FKSpectrum:
    """Compute the 2D Frequency-Wavenumber (F-K) spectrum of a B-scan.

    Parameters
    ----------
    bscan:
        Input 2D :class:`BScan`.
    pad_t, pad_x:
        Optional FFT sizes along fast time and space (must be ``>= nt`` and ``>= nx``).

    Returns
    -------
    FKSpectrum
        Container holding ``freqs_hz`` (Hz), ``wavenumbers_m_inv`` (cycles/m),
        and complex ``spectrum`` of shape ``(n_t // 2 + 1, n_x)``.
    """
    n_t = bscan.nt if pad_t is None else int(pad_t)
    n_x = bscan.nx if pad_x is None else int(pad_x)
    if n_t < bscan.nt:
        raise ValueError(f"pad_t ({n_t}) must be >= nt ({bscan.nt}).")
    if n_x < bscan.nx:
        raise ValueError(f"pad_x ({n_x}) must be >= nx ({bscan.nx}).")

    spec_t = np.fft.rfft(bscan.data, n=n_t, axis=0)
    spec_fk = np.fft.fftshift(np.fft.fft(spec_t, n=n_x, axis=1), axes=1).astype(np.complex128)
    freqs_hz = np.fft.rfftfreq(n_t, d=bscan.dt).astype(np.float64)
    wavenumbers_m_inv = np.fft.fftshift(np.fft.fftfreq(n_x, d=bscan.dx)).astype(np.float64)

    return FKSpectrum(
        freqs_hz=freqs_hz,
        wavenumbers_m_inv=wavenumbers_m_inv,
        spectrum=spec_fk,
    )
