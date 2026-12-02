"""Analytical synthetic GPR B-scan generators for unit testing and migration benchmarks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gpr_wave_kit.data import BScan


@dataclass(frozen=True)
class PointScatterer:
    """Point diffractor producing a zero-offset diffraction hyperbola.

    Attributes
    ----------
    x:
        Horizontal position along the profile in meters.
    z:
        Depth below surface in meters (must be strictly positive).
    amplitude:
        Signed reflection/diffraction amplitude scaling factor.
    """

    x: float
    z: float
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.x) or not np.isfinite(self.z) or not np.isfinite(self.amplitude):
            raise ValueError("PointScatterer parameters (x, z, amplitude) must be finite.")
        if self.z <= 0.0:
            raise ValueError(f"PointScatterer depth z must be strictly positive, got {self.z}.")


@dataclass(frozen=True)
class HorizontalLayer:
    """Flat horizontal reflector at depth ``z`` (meters)."""

    z: float
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.z) or not np.isfinite(self.amplitude):
            raise ValueError("HorizontalLayer parameters (z, amplitude) must be finite.")
        if self.z <= 0.0:
            raise ValueError(f"HorizontalLayer depth z must be strictly positive, got {self.z}.")


def ricker_wavelet(
    t: NDArray[np.float64],
    freq_hz: float,
    t_center: float = 0.0,
) -> NDArray[np.float64]:
    """Evaluate a zero-phase Ricker (Mexican-hat) wavelet at times ``t``.

    Parameters
    ----------
    t:
        Time array in seconds.
    freq_hz:
        Dominant (peak) frequency in Hz (must be strictly positive).
    t_center:
        Center time of the wavelet peak in seconds.

    Returns
    -------
    NDArray[np.float64]
        Wavelet amplitude evaluated at ``t``, peaking at ``1.0`` when ``t == t_center``.
    """
    if not np.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be a finite positive float (Hz), got {freq_hz}.")
    if not np.isfinite(t_center):
        raise ValueError(f"t_center must be finite, got {t_center}.")

    tau = np.asarray(t, dtype=np.float64) - float(t_center)
    u = (np.pi * float(freq_hz) * tau) ** 2
    return (1.0 - 2.0 * u) * np.exp(-u)


def simulate_synthetic_bscan(
    nt: int,
    nx: int,
    dt: float,
    dx: float,
    velocity: float,
    freq_hz: float,
    scatterers: Sequence[PointScatterer] | None = None,
    layers: Sequence[HorizontalLayer] | None = None,
    *,
    t0: float = 0.0,
    x0: float = 0.0,
    spherical_spreading: bool = False,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> BScan:
    """Generate a zero-offset analytical 2D synthetic GPR B-scan.

    Each point scatterer at ``(x_s, z_s)`` contributes a zero-phase Ricker wavelet
    centered at the two-way travel time ``t(x) = 2 * sqrt((x - x_s)^2 + z_s^2) / v``.
    Each horizontal layer at depth ``z_l`` contributes a flat reflection at
    ``t = 2 * z_l / v``.

    Parameters
    ----------
    nt, nx:
        Number of time samples and horizontal traces.
    dt, dx:
        Time sampling interval (seconds) and trace spacing (meters).
    velocity:
        Uniform electromagnetic wave speed in m/s (e.g. ``0.168e9`` m/s for ice).
    freq_hz:
        Dominant Ricker wavelet frequency in Hz.
    scatterers:
        Optional sequence of :class:`PointScatterer` targets.
    layers:
        Optional sequence of :class:`HorizontalLayer` reflectors.
    t0, x0:
        Origin offsets in seconds and meters.
    spherical_spreading:
        If ``True``, scale scatterer amplitudes by ``z_s / r`` where
        ``r = sqrt((x - x_s)^2 + z_s^2)`` (normalized to ``1.0`` at the apex).
    noise_std:
        Standard deviation of additive zero-mean Gaussian noise (``>= 0.0``).
    seed:
        Optional random seed for reproducible additive noise.

    Returns
    -------
    BScan
        Validated synthetic 2D B-scan with simulation metadata.
    """
    if nt < 2 or nx < 1:
        raise ValueError(f"Expected nt >= 2 and nx >= 1, got nt={nt}, nx={nx}.")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be a finite positive float (seconds), got {dt}.")
    if not np.isfinite(dx) or dx <= 0.0:
        raise ValueError(f"dx must be a finite positive float (meters), got {dx}.")
    if not np.isfinite(velocity) or velocity <= 0.0:
        raise ValueError(f"velocity must be a finite positive float (m/s), got {velocity}.")
    if not np.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be a finite positive float (Hz), got {freq_hz}.")
    if not np.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError(f"noise_std must be a finite non-negative float, got {noise_std}.")

    scatterer_list = list(scatterers) if scatterers is not None else []
    layer_list = list(layers) if layers is not None else []

    t = float(t0) + np.arange(nt, dtype=np.float64) * float(dt)
    x = float(x0) + np.arange(nx, dtype=np.float64) * float(dx)
    data = np.zeros((nt, nx), dtype=np.float64)

    for sc in scatterer_list:
        r = np.hypot(x - sc.x, sc.z)
        t_arrival = (2.0 * r) / float(velocity)
        # Broadcast (nt, 1) against (1, nx) to evaluate all traces vectorized
        tau = t[:, np.newaxis] - t_arrival[np.newaxis, :]
        u = (np.pi * float(freq_hz) * tau) ** 2
        event = (1.0 - 2.0 * u) * np.exp(-u)
        if spherical_spreading:
            event = event * (sc.z / r)[np.newaxis, :]
        data += sc.amplitude * event

    for layer in layer_list:
        t_layer = (2.0 * layer.z) / float(velocity)
        trace_event = ricker_wavelet(t, freq_hz=freq_hz, t_center=t_layer)
        data += layer.amplitude * trace_event[:, np.newaxis]

    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        data += rng.normal(loc=0.0, scale=float(noise_std), size=data.shape)

    return BScan(
        data=data,
        dt=dt,
        dx=dx,
        t0=t0,
        x0=x0,
        metadata={
            "source": "analytical_synthetic",
            "velocity_m_s": float(velocity),
            "freq_hz": float(freq_hz),
            "n_scatterers": len(scatterer_list),
            "n_layers": len(layer_list),
            "spherical_spreading": bool(spherical_spreading),
            "noise_std": float(noise_std),
            "seed": seed,
        },
    )
