# DROID-SLAM Colab Setup

EECE 5554 Fall 2026 Final Project
Northeastern University

## Tested Environment

See environment.txt for the hardware and software versions.

The setup uses the existing Colab PyTorch installation.
No Python, PyTorch or CUDA downgrade was required.

## Option 1: Precompiled Packages

Use the wheels from the GitHub release
colab-cuda13-v1.0 once published.

These wheels require a matching Linux, Python,
PyTorch, CUDA and compatible GPU environment.

Install the Python dependencies:

    python -m pip install -r project_setup/requirements_colab.txt

Then install the downloaded wheels:

    python -m pip install --no-deps /path/to/wheels/*.whl

## Option 2: Compile from Source

From the repository root, run:

    bash project_setup/install.sh

This script targets CUDA 13 and the Tesla T4 GPU.
It assumes a compatible PyTorch and CUDA toolkit
are already installed.

## Compatibility Issue

LieTorch originally failed with:

    nvcc fatal: Unsupported gpu architecture 'compute_60'

CUDA 13 removed compilation support for older GPU
architectures requested by LieTorch.

We removed compute_60, compute_61 and compute_70
from the compilation flags while retaining compute_75.

No SLAM algorithm modifications were made.

## Validation

All three compiled packages passed import tests.
PyTorch Scatter and LieTorch passed basic GPU tests.

Reconstructed wheels were independently installed
and tested successfully.

Full SLAM pipeline validation is pending.

## Credits and Licenses

Original DROID-SLAM implementation:
https://github.com/princeton-vl/DROID-SLAM

Original third-party licenses are retained.
See the licenses directory.
