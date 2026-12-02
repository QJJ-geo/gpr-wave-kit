"""Unit tests for analytical synthetic GPR B-scan kinematics and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from gpr_wave_kit import (
    HorizontalLayer,
    PointScatterer,
    ricker_wavelet,
    simulate_synthetic_bscan,
)


def test_ricker_wavelet_peak_and_symmetry() -> None:
    t = np.linspace(-20e-9, 20e-9, 401)
    w = ricker_wavelet(t, freq_hz=200e6, t_center=0.0)
    assert np.isclose(w[200], 1.0)
    assert np.allclose(w, w[::-1], atol=1e-12)


def test_point_scatterer_hyperbola_kinematics() -> None:
    v = 0.168e9  # m/s (ice reference)
    dt = 2.5e-11  # 0.025 ns
    dx = 0.05
    sc = PointScatterer(x=2.5, z=1.0, amplitude=1.5)

    bscan = simulate_synthetic_bscan(
        nt=1000,
        nx=101,
        dt=dt,
        dx=dx,
        velocity=v,
        freq_hz=200e6,
        scatterers=[sc],
    )

    # Verify apex position and two-way travel time t0 = 2 * z / v
    apex_trace = int(round(sc.x / dx))
    peak_idx = int(np.argmax(bscan.data[:, apex_trace]))
    expected_t_apex = 2.0 * sc.z / v
    assert abs(bscan.time_s[peak_idx] - expected_t_apex) <= dt
    assert np.isclose(bscan.data[peak_idx, apex_trace], sc.amplitude, atol=1e-2)

    # Verify flank travel time at offset +1.0 m
    flank_trace = int(round((sc.x + 1.0) / dx))
    flank_peak_idx = int(np.argmax(bscan.data[:, flank_trace]))
    expected_t_flank = 2.0 * np.hypot(1.0, sc.z) / v
    assert abs(bscan.time_s[flank_peak_idx] - expected_t_flank) <= dt


def test_horizontal_layer_flat_arrival_and_spreading() -> None:
    v = 0.168e9
    dt = 5e-11
    layer = HorizontalLayer(z=1.5, amplitude=-0.8)

    bscan = simulate_synthetic_bscan(
        nt=600,
        nx=20,
        dt=dt,
        dx=0.1,
        velocity=v,
        freq_hz=150e6,
        layers=[layer],
    )

    expected_t = 2.0 * layer.z / v
    trough_indices = np.argmin(bscan.data, axis=0)
    assert np.all(trough_indices == trough_indices[0])
    assert abs(bscan.time_s[trough_indices[0]] - expected_t) <= dt

    # Verify spherical spreading preserves apex and attenuates flanks
    sc = PointScatterer(x=1.0, z=1.0, amplitude=1.0)
    spread = simulate_synthetic_bscan(
        nt=600,
        nx=41,
        dt=dt,
        dx=0.05,
        velocity=v,
        freq_hz=150e6,
        scatterers=[sc],
        spherical_spreading=True,
    )
    apex_amp = float(np.max(spread.data[:, 20]))
    flank_amp = float(np.max(spread.data[:, 40]))
    assert flank_amp < apex_amp


def test_synthetic_noise_reproducibility() -> None:
    def _run(seed: int) -> np.ndarray:
        return simulate_synthetic_bscan(
            nt=100,
            nx=16,
            dt=1e-10,
            dx=0.05,
            velocity=0.168e9,
            freq_hz=200e6,
            noise_std=0.05,
            seed=seed,
        ).data

    a = _run(seed=123)
    b = _run(seed=123)
    c = _run(seed=456)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_invalid_synthetic_parameters_raise() -> None:
    with pytest.raises(ValueError):
        PointScatterer(x=0.0, z=0.0)
    with pytest.raises(ValueError):
        HorizontalLayer(z=-1.0)
    with pytest.raises(ValueError):
        ricker_wavelet(np.array([0.0]), freq_hz=0.0)
    with pytest.raises(ValueError):
        simulate_synthetic_bscan(nt=10, nx=5, dt=1e-10, dx=0.1, velocity=-1.0, freq_hz=100e6)
