# DROID-SLAM benchmark reproduction

EECE 5554 Robotics Sensing and Navigation final project. This fork reproduces DROID-SLAM with the upstream pretrained model on TUM RGB-D, EuRoC MAV, TartanAir, and ETH3D. It also evaluates monocular and stereo tracking on the first floor of Northeastern University's ISEC building using NUFR-M3F.

## TUM reconstruction demo

[![TUM Freiburg 3 Long Office camera footage and 3D reconstruction](colab/03_results/results/tum_rgbd/demos/freiburg3_long_office_household/7dc19f2a1984bcfa/preview.png)](colab/03_results/results/tum_rgbd/demos/freiburg3_long_office_household/7dc19f2a1984bcfa/fr3_long_office_mapping.mp4)

[Watch the TUM Long Office reconstruction](colab/03_results/results/tum_rgbd/demos/freiburg3_long_office_household/7dc19f2a1984bcfa/fr3_long_office_mapping.mp4)

## Where to start

| Goal | Location |
| --- | --- |
| Run on a local NVIDIA GPU | [Windows build instructions](project_setup/windows/README.md) and [reproduction scripts](reproduction/README.md) |
| Run on a hosted GPU | [Google Colab guide](colab/README.md) |
| Review local experiments | [Local results](results/) |
| Review Colab figures, metrics, and demos | [Colab results](colab/03_results/results/) |

The local workflow requires an NVIDIA GPU, a compatible CUDA and PyTorch setup, the pretrained weights, and the dataset for the selected run. Clone this fork with its submodules:

```bash
git clone --recurse-submodules https://github.com/Chiamaka-Akah/DROID-SLAM.git
cd DROID-SLAM
```

## Upstream project and data

This project builds on [Princeton's DROID-SLAM implementation](https://github.com/princeton-vl/DROID-SLAM). See the [DROID-SLAM paper](https://arxiv.org/abs/2108.10869) for the algorithm and original benchmarks, the [NUFR-M3F release](https://github.com/neufieldrobotics/NUFR-M3F) for the ISEC sequence, and the [license](LICENSE) for terms of use.
