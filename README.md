# gpr-wave-kit

A lightweight, modular Python toolkit for synthetic 2D Ground-Penetrating Radar (GPR) B-scan modeling, signal preprocessing, and classical wave-based imaging baselines.

[![CI](https://github.com/QJJ-geo/gpr-wave-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/QJJ-geo/gpr-wave-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Scope and Design Goals

`gpr-wave-kit` focuses on reproducible, physics-grounded GPR workflows with minimal dependencies and strict unit tests:

- **Explicit physical coordinates**: Every 2D radargram is stored in a validated `BScan` container carrying sampling interval `dt` (seconds) and trace spacing `dx` (meters).
- **Analytical & synthetic benchmarks**: Built-in Ricker wavelet and 2D diffraction/reflection generators provide known ground truth for verifying preprocessing and migration routines.
- **Public & synthetic data only**: All examples and test suites run on analytical synthetic models or openly licensed reference formats—no proprietary field datasets are bundled.

## Installation

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone git@github.com:QJJ-geo/gpr-wave-kit.git
cd gpr-wave-kit
uv sync --dev
```

Or with `pip` in editable mode:

```bash
pip install -e .
```

## Quickstart

```python
from gpr_wave_kit import (
    HorizontalLayer,
    PointScatterer,
    bandpass_filter,
    dewow,
    fk_spectrum,
    sec_gain,
    simulate_synthetic_bscan,
)

bscan = simulate_synthetic_bscan(
    nt=400,
    nx=120,
    dt=5e-11,  # 0.05 ns sampling interval
    dx=0.05,  # 5 cm trace spacing
    velocity=0.168e9,  # ~0.168 m/ns (temperate/cold ice reference)
    freq_hz=200e6,  # 200 MHz Ricker wavelet
    scatterers=[PointScatterer(x=3.0, z=1.2, amplitude=1.0)],
    layers=[HorizontalLayer(z=2.0, amplitude=0.6)],
    noise_std=0.01,
    seed=42,
)

clean = bandpass_filter(dewow(bscan, window_samples=61), low_hz=50e6, high_hz=450e6)
gained = sec_gain(clean, alpha_db_m=0.5, velocity=0.168e9)
fk = fk_spectrum(gained)
print(gained.shape, fk.freqs_hz[-1], fk.amplitude.shape)
```

## Development Roadmap

This repository is developed incrementally in verified milestones (see [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md)):

- [x] **Rung F0**: Validated `BScan` container, analytical Ricker wavelet & 2D synthetic diffraction/reflection B-scan generator, `pytest` suite, and CI workflow.
- [x] **Rung F1**: Classical GPR preprocessing (`dewow`, `time_zero_shift`, zero-phase `bandpass_filter`, `sec_gain`, `agc_gain`, and 2D `fk_spectrum`).
- [ ] **Rung F2**: `gprMax` `.out` (HDF5) reader and publication-ready physical-axis visualization helpers.
- [ ] **Rung F3**: Classical 2D wave-based migration baselines (Kirchhoff & F-K Stolt migration) with synthetic focusing benchmarks.

## Running Tests and Quality Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=src --cov-report=term-missing
```

## License

Released under the [MIT License](LICENSE).
