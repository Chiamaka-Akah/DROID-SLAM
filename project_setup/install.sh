#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

git submodule update --init --recursive

python -m pip install -r project_setup/requirements_colab.txt

PATCH="$(pwd)/project_setup/cuda13_compatibility.patch"

if git -C thirdparty/lietorch apply --check "$PATCH"; then
    git -C thirdparty/lietorch apply "$PATCH"
elif git -C thirdparty/lietorch apply --reverse --check "$PATCH"; then
    echo "Compatibility patch already applied."
else
    echo "Unable to apply compatibility patch."
    exit 1
fi

export MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST=7.5

python -m pip install --no-build-isolation ./thirdparty/lietorch
python -m pip install --no-build-isolation ./thirdparty/pytorch_scatter
python -m pip install --no-build-isolation -e .

echo "DROID-SLAM installation completed."
