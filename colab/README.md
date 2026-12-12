# Running DROID-SLAM on Google Colab

This workflow covers TUM RGB-D, EuRoC MAV, TartanAir, ETH3D, and NUFR-M3F ISEC first floor. Use a CUDA-capable Colab GPU for setup and SLAM. The preparation and results notebooks can run on CPU.

## Notebook order

1. **Check the environment.** Open [00_setup.ipynb](00_setup.ipynb) on a GPU runtime to validate the dependencies and CUDA extensions. Each SLAM notebook also includes runtime setup because Colab notebooks can start on separate machines.
2. **Prepare the dataset.** Open the matching notebook in [01_data_preparation](01_data_preparation/). Mount Google Drive, then run the preparation cells to create and validate the inputs.
3. **Run SLAM.** Open the matching notebook in [02_slam](02_slam/) on a GPU runtime. Confirm the selected sequences and camera mode, then run the notebook and verify its saved run index.
4. **Generate results.** Open the matching notebook in [03_results](03_results/) after SLAM writes the index. Run it on CPU to evaluate the saved trajectories and render the configured demos. Wait for the Drive sync confirmation before disconnecting.

## Files and results

Colab reads and writes under `My Drive/DROID-SLAM-Colab/`. The `datasets/` folder holds the prepared inputs, `runs/` holds SLAM outputs, `results/` holds evaluation outputs, and `runtime_cache/` holds reusable setup files. After a disconnect, rerun the SLAM notebook with matching settings to reuse completed sequences where available.

This repository includes [selected Colab metrics, plots, and demos](03_results/results/). For NU ISEC, the Colab results report trajectory comparisons and estimated loop gaps. The Colab endpoint reference did not pass validation, so those gaps describe the estimated trajectories.

[Back to the project overview](../README.md)
