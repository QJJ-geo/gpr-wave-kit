"""Core data structures for 2D GPR B-scan profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(init=False)
class BScan:
    """Validated 2D Ground-Penetrating Radar (GPR) B-scan container.

    Attributes
    ----------
    data:
        2D floating-point array of shape ``(nt, nx)``, where axis 0 is fast time
        and axis 1 is profile distance. Stored internally as ``float64``.
    dt:
        Time sampling interval in seconds (must be strictly positive).
    dx:
        Horizontal trace spacing in meters (must be strictly positive).
    t0:
        Start time of sample index 0 in seconds (default ``0.0``).
    x0:
        Start position of trace index 0 in meters (default ``0.0``).
    metadata:
        Optional dictionary storing non-array acquisition or synthetic parameters.
    """

    data: NDArray[np.float64]
    dt: float
    dx: float
    t0: float = 0.0
    x0: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        data: ArrayLike,
        dt: float,
        dx: float,
        t0: float = 0.0,
        x0: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"BScan.data must be a 2D array (nt, nx), got shape {arr.shape}.")
        if arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError(
                f"BScan.data must have at least 2 time samples and 1 trace, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("BScan.data must contain only finite numeric values.")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be a finite positive float (seconds), got {dt}.")
        if not np.isfinite(dx) or dx <= 0.0:
            raise ValueError(f"dx must be a finite positive float (meters), got {dx}.")
        if not np.isfinite(t0) or not np.isfinite(x0):
            raise ValueError(f"t0 and x0 must be finite floats, got t0={t0}, x0={x0}.")

        self.data = arr
        self.dt = float(dt)
        self.dx = float(dx)
        self.t0 = float(t0)
        self.x0 = float(x0)
        self.metadata = dict(metadata) if metadata is not None else {}

    @property
    def nt(self) -> int:
        """Number of time samples per trace."""
        return int(self.data.shape[0])

    @property
    def nx(self) -> int:
        """Number of spatial traces."""
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        """Shape ``(nt, nx)`` of the B-scan array."""
        return (self.nt, self.nx)

    @property
    def time_s(self) -> NDArray[np.float64]:
        """1D fast-time coordinate vector in seconds."""
        return self.t0 + np.arange(self.nt, dtype=np.float64) * self.dt

    @property
    def time_ns(self) -> NDArray[np.float64]:
        """1D fast-time coordinate vector in nanoseconds."""
        return self.time_s * 1e9

    @property
    def position_m(self) -> NDArray[np.float64]:
        """1D horizontal profile coordinate vector in meters."""
        return self.x0 + np.arange(self.nx, dtype=np.float64) * self.dx

    def copy(self) -> BScan:
        """Return a deep copy of the B-scan data and shallow copy of metadata."""
        return BScan(
            data=self.data.copy(),
            dt=self.dt,
            dx=self.dx,
            t0=self.t0,
            x0=self.x0,
            metadata=dict(self.metadata),
        )
