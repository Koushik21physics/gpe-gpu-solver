# gpe-gpu-solver

GPU-accelerated Gross-Pitaevskii equation solver for Bose-Einstein condensate simulations, with companion analysis scripts for bending-energy post-processing.

## Overview

This repository contains a CUDA/C++ solver for imaginary-time evolution of a two-dimensional condensate wavefunction using Fourier-space methods together with Python scripts for post-processing generated profiles. The current codebase includes dipolar interactions, nonlinear mean-field terms, Lee-Huang-Yang corrections, and dark-soliton related workflows present in the research code.

The solver is shared in its research form for academic use, transparency, and reproducibility. Parameters are currently configured directly in source files rather than through a separate input deck.

## Main capabilities

- GPU-accelerated imaginary-time propagation
- Split-step / Fourier-space kinetic evolution using `cuFFT`
- Harmonic trapping potential generation in code
- Dipolar and contact interaction terms
- Lee-Huang-Yang correction term
- Ground-state and soliton-oriented output workflows
- Python analysis for bending-energy extraction from generated density profiles

## Repository contents

- `main.cpp`: main driver for the GPU GPE run
- `imag_time_gpu.cu`, `imag_time_gpu.h`: CUDA propagation and energy routines
- `constants.h`: physical constants
- `compile.sh`: example CUDA build script
- `compute_bending.py`, `compute_bending_Fk.py`, `compute_phase_diagram_bending.py`: post-processing scripts
- `plot_re_psi_compare.py`: visualization helper for comparing generated wavefunctions
- `run_bending_fk.sh`: convenience wrapper for post-processing

Generated binaries, intermediate outputs, and local result files are excluded from version control through `.gitignore`.

## Build

The core solver requires:

- NVIDIA CUDA toolkit
- `nvcc`
- `cuFFT`
- OpenMP-capable host compiler

Example build:

```bash
bash compile.sh
```

## Usage notes

- The main solver currently expects an integer index argument, used to label output files.
- Simulation parameters such as grid size, timestep, atom number, scattering lengths, and trap parameters are set in `main.cpp`.
- The Python post-processing scripts operate on solver-generated files such as `groundState_<index>.dat`, `Integrated_Ground_<index>.dat`, `EnergyChemPot_<index>.dat`, and `derived_quantities_<index>.txt`.
- No separate example input deck is included at the moment; reproducibility is driven by the source configuration and generated output format.

## Academic reuse

This code is shared for academic transparency and review. If you use, modify, or build on this code, please cite the associated work and contact the author.

## Author

Koushik Mukherjee

## License status

No public license has been selected yet for this repository. Choose a license before public release on GitHub.
