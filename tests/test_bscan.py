"""Unit tests for BScan validation and physical coordinate properties."""

from __future__ import annotations

import numpy as np
import pytest

from gpr_wave_kit import BScan


def test_bscan_properties_and_copy() -> None:
    raw = np.zeros((10, 4), dtype=np.float32)
    raw[2, 1] = 3.5
    bscan = BScan(data=raw, dt=1e-10, dx=0.05, t0=1e-9, x0=1.0, metadata={"tag": "demo"})

    assert bscan.shape == (10, 4)
    assert bscan.nt == 10
    assert bscan.nx == 4
    assert bscan.data.dtype == np.float64
    assert np.isclose(bscan.time_s[0], 1e-9)
    assert np.isclose(bscan.time_ns[1], 1.1)
    assert np.allclose(bscan.position_m, [1.0, 1.05, 1.10, 1.15])

    cloned = bscan.copy()
    cloned.data[0, 0] = 99.0
    cloned.metadata["tag"] = "changed"
    assert bscan.data[0, 0] == 0.0
    assert bscan.metadata["tag"] == "demo"


@pytest.mark.parametrize(
    ("data", "dt", "dx"),
    [
        (np.zeros((10,)), 1e-10, 0.05),
        (np.zeros((1, 4)), 1e-10, 0.05),
        (np.zeros((10, 0)), 1e-10, 0.05),
        (np.array([[0.0, np.nan], [1.0, 2.0]]), 1e-10, 0.05),
        (np.zeros((10, 4)), 0.0, 0.05),
        (np.zeros((10, 4)), -1e-10, 0.05),
        (np.zeros((10, 4)), 1e-10, 0.0),
    ],
)
def test_bscan_rejects_invalid_inputs(data: np.ndarray, dt: float, dx: float) -> None:
    with pytest.raises(ValueError):
        BScan(data=data, dt=dt, dx=dx)
