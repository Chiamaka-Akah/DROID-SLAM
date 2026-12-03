# Windows native build (no WSL, no Docker)

This folder holds what we needed to build and run DROID-SLAM natively on a Windows laptop GPU.
The Colab / Linux setup of the team is in the parent folder `project_setup/` (on its own branch); this folder sits next to it.
No algorithm code is changed; the patches only fix the build on this toolchain (plus one path fix in `evaluation_scripts/test_euroc.py`).

## Tested environment

| Item | Version |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 GB (compute capability sm_120) |
| CUDA toolkit | 13.0 |
| Compiler | MSVC 2022 Build Tools (17.14) |
| Python | 3.11 (conda env) |
| PyTorch | torch 2.9.1+cu130 |

## Files

| File | Content |
|---|---|
| `droid-slam.patch` | `git diff` against this repository at `2dfd39f`: `setup.py`, `evaluation_scripts/test_euroc.py`, 3 CUDA kernels in `src/` |
| `lietorch.patch` | `git diff` against the submodule `thirdparty/lietorch` at `7f68764`: `setup.py`, headers in `lietorch/include/`, kernels in `lietorch/extras/` |
| `PATCHES.md` | what each change does and why (one row per change) |
| `build_ext.cmd` | the batch file we used to build the `droid_backends` extension and run a short self-test |
| `torch_scatter/__init__.py` | pure-PyTorch replacement for `torch_scatter` (`scatter_sum` / `scatter_mean` via `index_add_`) |

## Steps

Run from the root of this repository, cloned with `--recursive` so that `thirdparty/lietorch` and
`thirdparty/pytorch_scatter` are present.

1. Apply the patches:

   ```bat
   git apply project_setup/windows/droid-slam.patch
   git -C thirdparty/lietorch apply ../../project_setup/windows/lietorch.patch
   ```

2. Get Eigen 3.4.1. The patched `setup.py` files look for it one level above this repository, at
   `../eigen_dl/eigen-3.4.1` (relative to the repository root). For example, if the repository is `C:\work\DROID-SLAM`,
   extract Eigen 3.4.1 to `C:\work\eigen_dl\eigen-3.4.1`. The Eigen snapshot bundled in `thirdparty/lietorch/eigen`
   does not compile with nvcc 13.

3. Install the `torch_scatter` replacement (there is no Windows wheel for cu130, and DROID-SLAM only uses
   1-D scatter sums and means). Either copy the folder `project_setup/windows/torch_scatter/` into the env's
   `Lib\site-packages\`, or add `project_setup/windows` to `PYTHONPATH`. Do not build `thirdparty/pytorch_scatter`.

4. Build, in a shell where `vcvars64.bat` of MSVC 2022 has been called, with `DISTUTILS_USE_SDK=1`,
   `CUDA_HOME` pointing to CUDA 13.0 and `TORCH_CUDA_ARCH_LIST=12.0`:

   ```bat
   pip install --no-build-isolation thirdparty/lietorch
   pip install --no-build-isolation -e .
   ```

   `build_ext.cmd` does the second step and a self-test (lietorch SE3 on the GPU, imports of `droid_backends`,
   `torch_scatter`, `cv2`, `evo`). It has our local paths written in (`ROOT`, `REPO`, `PY`, the MSVC and CUDA
   locations); edit them before you use it.

## Relation to `project_setup/cuda13_compatibility.patch`

The team's `cuda13_compatibility.patch` (Colab, T4 GPU) and our `lietorch.patch` both change the nvcc `-gencode` targets
in `thirdparty/lietorch/setup.py`:

- `cuda13_compatibility.patch` removes sm_60 / sm_61 / sm_70 and keeps sm_75 for the T4;
- `lietorch.patch` replaces the list with sm_120 for the RTX 5070 Ti Laptop GPU.

They touch the same lines, so they cannot be applied together. One option is a single list with both
`compute_75,code=sm_75` and `compute_120,code=sm_120`, which would build for both GPUs; we will agree on this with the
team before changing either patch.
