"""gpr-wave-kit: Lightweight synthetic GPR modeling and 2D wave-imaging toolkit."""

from gpr_wave_kit.data import BScan
from gpr_wave_kit.preprocess import (
    FKSpectrum,
    agc_gain,
    bandpass_filter,
    dewow,
    fk_spectrum,
    sec_gain,
    time_zero_shift,
)
from gpr_wave_kit.synthetic import (
    HorizontalLayer,
    PointScatterer,
    ricker_wavelet,
    simulate_synthetic_bscan,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "BScan",
    "FKSpectrum",
    "HorizontalLayer",
    "PointScatterer",
    "__version__",
    "agc_gain",
    "bandpass_filter",
    "dewow",
    "fk_spectrum",
    "ricker_wavelet",
    "sec_gain",
    "simulate_synthetic_bscan",
    "time_zero_shift",
]
