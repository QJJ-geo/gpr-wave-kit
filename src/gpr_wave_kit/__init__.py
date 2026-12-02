"""gpr-wave-kit: Lightweight synthetic GPR modeling and 2D wave-imaging toolkit."""

from gpr_wave_kit.data import BScan
from gpr_wave_kit.synthetic import (
    HorizontalLayer,
    PointScatterer,
    ricker_wavelet,
    simulate_synthetic_bscan,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "BScan",
    "HorizontalLayer",
    "PointScatterer",
    "__version__",
    "ricker_wavelet",
    "simulate_synthetic_bscan",
]
