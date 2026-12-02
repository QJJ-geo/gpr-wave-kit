"""Unit tests for Rung F1 GPR preprocessing and 2D F-K spectral analysis."""

from __future__ import annotations

import numpy as np
import pytest

from gpr_wave_kit import (
    BScan,
    HorizontalLayer,
    agc_gain,
    bandpass_filter,
    dewow,
    fk_spectrum,
    ricker_wavelet,
    sec_gain,
    simulate_synthetic_bscan,
    time_zero_shift,
)


def test_dewow_removes_dc_and_low_frequency_drift() -> None:
    clean = simulate_synthetic_bscan(
        nt=500,
        nx=12,
        dt=5e-11,
        dx=0.05,
        velocity=0.168e9,
        freq_hz=200e6,
        layers=[HorizontalLayer(z=1.0, amplitude=1.0)],
    )
    t = clean.time_s
    wow = 2.5 + 0.8 * np.sin(2.0 * np.pi * 10e6 * t)
    drifted = BScan(data=clean.data + wow[:, np.newaxis], dt=clean.dt, dx=clean.dx)

    # Pure DC removal leaves zero trace mean and does not mutate input
    dc_removed = dewow(drifted)
    assert np.allclose(np.mean(dc_removed.data, axis=0), 0.0, atol=1e-12)
    assert np.mean(drifted.data) > 2.0
    assert dc_removed.metadata["history"][-1]["op"] == "dewow"

    # Moving-average dewow (~2 dominant periods = 10 ns) removes DC + 10 MHz drift cleanly
    dewowed = dewow(drifted, window_samples=201)
    interior = slice(110, 390)
    assert np.max(np.abs(dewowed.data[interior, :] - clean.data[interior, :])) < 0.1
    assert np.corrcoef(dewowed.data[interior, 0], clean.data[interior, 0])[0, 1] > 0.99


def test_time_zero_shift_trim_and_metadata_modes() -> None:
    dt = 1e-10
    t = np.arange(300, dtype=np.float64) * dt
    t_break = 5e-9  # sample index 50
    wave = ricker_wavelet(t, freq_hz=200e6, t_center=t_break)
    bscan = BScan(data=np.tile(wave[:, np.newaxis], (1, 8)), dt=dt, dx=0.1)

    trimmed = time_zero_shift(bscan, shift_s=t_break, mode="trim")
    assert trimmed.nt == 250
    assert np.isclose(trimmed.t0, 0.0)
    assert np.isclose(trimmed.data[0, 0], 1.0)

    shifted_meta = time_zero_shift(bscan, shift_s=t_break, mode="metadata")
    assert shifted_meta.nt == 300
    assert np.isclose(shifted_meta.time_s[50], 0.0)

    auto = time_zero_shift(bscan, shift_s=None, threshold_ratio=0.5, mode="trim")
    assert 0 < auto.nt < bscan.nt
    assert auto.metadata["history"][-1]["op"] == "time_zero_shift"


def test_bandpass_filter_preserves_inband_phase_and_rejects_out_of_band() -> None:
    dt = 5e-11  # fs = 20 GHz, Nyquist = 10 GHz
    nt = 1000
    t = np.arange(nt, dtype=np.float64) * dt
    inband = np.sin(2.0 * np.pi * 200e6 * t)
    low_noise = 2.0 * np.sin(2.0 * np.pi * 15e6 * t)
    high_noise = 2.0 * np.sin(2.0 * np.pi * 1200e6 * t)

    mixed = BScan(
        data=np.tile((inband + low_noise + high_noise)[:, np.newaxis], (1, 4)), dt=dt, dx=0.05
    )
    filtered = bandpass_filter(mixed, low_hz=80e6, high_hz=450e6, order=4)

    # Interior window avoids edge transients
    interior = slice(200, 800)
    err = float(np.sqrt(np.mean((filtered.data[interior, 0] - inband[interior]) ** 2)))
    assert err < 0.08

    # Zero-phase check on a Ricker pulse
    ricker_bscan = simulate_synthetic_bscan(
        nt=600,
        nx=6,
        dt=dt,
        dx=0.05,
        velocity=0.168e9,
        freq_hz=200e6,
        layers=[HorizontalLayer(z=1.2, amplitude=1.0)],
    )
    filtered_pulse = bandpass_filter(ricker_bscan, low_hz=40e6, high_hz=600e6, order=4)
    assert int(np.argmax(filtered_pulse.data[:, 0])) == int(np.argmax(ricker_bscan.data[:, 0]))


def test_sec_gain_exact_exponential_inverse_and_cap() -> None:
    dt = 1e-10
    v = 0.168e9
    alpha_db_m = 4.0
    alpha_np_m = alpha_db_m / (20.0 * float(np.log10(np.e)))

    t = np.arange(300, dtype=np.float64) * dt
    decayed = np.exp(-alpha_np_m * v * t)
    bscan = BScan(data=np.tile(decayed[:, np.newaxis], (1, 5)), dt=dt, dx=0.1)

    recovered = sec_gain(
        bscan,
        alpha_db_m=alpha_db_m,
        velocity=v,
        spreading_power=0.0,
        max_gain=1e6,
    )
    assert np.allclose(recovered.data, 1.0, atol=1e-10)

    capped = sec_gain(
        bscan,
        alpha_db_m=100.0,
        velocity=v,
        spreading_power=1.0,
        max_gain=50.0,
    )
    assert np.all(np.isfinite(capped.data))
    assert float(np.max(capped.data / np.maximum(bscan.data, 1e-30))) <= 50.0 + 1e-9


def test_agc_gain_equalizes_early_and_late_events() -> None:
    bscan = simulate_synthetic_bscan(
        nt=600,
        nx=8,
        dt=5e-11,
        dx=0.05,
        velocity=0.168e9,
        freq_hz=200e6,
        layers=[
            HorizontalLayer(z=0.6, amplitude=1.0),
            HorizontalLayer(z=1.8, amplitude=0.05),
        ],
    )
    gained = agc_gain(bscan, window_samples=61)
    early_peak = float(np.max(np.abs(gained.data[:300, 0])))
    late_peak = float(np.max(np.abs(gained.data[300:, 0])))
    assert 0.8 <= (late_peak / early_peak) <= 1.25
    # Guard against float cancellation spikes in weak trailing tails
    assert float(np.max(np.abs(gained.data[550:, 0]))) < 0.5


def test_fk_spectrum_recovers_frequency_and_dipping_slope() -> None:
    dt = 1e-10
    dx = 0.05
    nt = 512
    nx = 128
    freq_hz = 250e6
    dip_p = 4.0e-9  # dt/dx = 4 ns/m -> apparent velocity 0.25 m/ns = 2.5e8 m/s

    t = np.arange(nt, dtype=np.float64) * dt
    x = np.arange(nx, dtype=np.float64) * dx
    # Pure plane wave s(t, x) = cos(2*pi*f*(t - p*x))
    phase = 2.0 * np.pi * freq_hz * (t[:, np.newaxis] - dip_p * x[np.newaxis, :])
    bscan = BScan(data=np.cos(phase), dt=dt, dx=dx)

    fk = fk_spectrum(bscan)
    amp = fk.amplitude
    peak_fi, peak_ki = np.unravel_index(int(np.argmax(amp)), amp.shape)
    peak_f = float(fk.freqs_hz[peak_fi])
    peak_k = float(fk.wavenumbers_m_inv[peak_ki])

    df = float(fk.freqs_hz[1] - fk.freqs_hz[0])
    dk = float(fk.wavenumbers_m_inv[1] - fk.wavenumbers_m_inv[0])
    assert abs(peak_f - freq_hz) <= df
    assert abs(peak_k - (-freq_hz * dip_p)) <= dk

    db = fk.amplitude_db(floor_db=-60.0)
    assert np.isclose(float(np.max(db)), 0.0)
    assert float(np.min(db)) >= -60.0


def test_preprocess_invalid_arguments_raise() -> None:
    bscan = BScan(data=np.ones((20, 4)), dt=1e-10, dx=0.05)
    zeros = BScan(data=np.zeros((20, 4)), dt=1e-10, dx=0.05)

    with pytest.raises(ValueError):
        dewow(bscan, window_samples=1)
    with pytest.raises(ValueError):
        time_zero_shift(zeros, shift_s=None)
    with pytest.raises(ValueError):
        time_zero_shift(bscan, shift_s=1e-6, mode="trim")
    with pytest.raises(ValueError):
        bandpass_filter(bscan, low_hz=200e6, high_hz=100e6)
    with pytest.raises(ValueError):
        bandpass_filter(bscan, low_hz=100e6, high_hz=6e9)
    with pytest.raises(ValueError):
        sec_gain(bscan, alpha_db_m=-1.0)
    with pytest.raises(ValueError):
        sec_gain(bscan, max_gain=0.5)
    with pytest.raises(ValueError):
        agc_gain(bscan, window_samples=0)
    with pytest.raises(ValueError):
        fk_spectrum(bscan, pad_t=10)
