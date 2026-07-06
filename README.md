# FRAGS: Fixed-budget Real-time Adaptive Gaussian Splatting

[![ICME 2026](https://img.shields.io/badge/ICME-2026-blue)](https://icme2026.org/)

**FRAGS** is a streaming framework for **Fixed-budget Real-time Adaptive Gaussian Splatting**, enabling real-time novel view synthesis for scenes of arbitrary size on memory-constrained devices. By dynamically streaming only the most relevant Gaussians to the client, FRAGS eliminates the need for large GPU memory allocations, making high-fidelity 3D rendering accessible without hardware limitations.

This repository contains the official implementation of the paper:
> *"FRAGS: Fixed-budget Real-time Adaptive Gaussian Splatting"* — **ICME 2026**

---

## Key Features
- **Memory-efficient streaming**: Fixed GPU memory budget with slot-based replacement.
- **Dynamic prioritization**: View-dependent heuristics for real-time relevance ranking.
- **Scalability**: Supports scenes of arbitrary size, tested on the MipNerf dataset.
- **Real-time performance**: Maintains high visual fidelity and fast rendering.

---

## Prerequisites
- **Nvidia CUDA toolkit 12.4 required**
- Tested with Python 3.12.8, pytorch-cuda 12.6.

## Installation
1. Clone the repository:
  ```bash
  git clone https://github.com/arthur-wuhrlin/frags.git --recursive
  cd frags
  ```
  
2. Create env
  ```bash
  conda create --name gsplat 
  conda activate gsplat
  conda install pip

  # Isolate torch and fused-ssim installation that cause problems
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
  pip install git+https://github.com/rahul-goel/fused-ssim/ --no-build-isolation

  pip install -r requirements.txt

  cd ./deps/gsplat
  pip install .
  ```

## Downloading datasets

Downloading datasets can be done using helper script `download_dataset.py` and executing the command `python dataset_download.py`. Don't forget to modify the `dataset_names` variable in case you want to download specific datasets.

## Training

The training is done using `simple_trainer.py`, commands can be queried using `python simple_trainer.py -h`. For instance, to train on the scene `bicycle` from the `mipnerf360`dataset, one should call `SET CUDA_VISIBLE_DEVICES=0; python simple_trainer.py --dataset_name mipnerf360 --scene_name bicycle`.

One can also use the `train.sh` file, it is mandatory to train with LapisGS backend as multiple training sessions will be launched.

By default, the `gsplat_viewer` will activate and one can watch training in real time. It can be disabled by using the option `--stop_viewer`.

Note : When launching training for multiple scenes at once don't forget to disable the viewer as it requires to be shut down by the user.

At the end of the training, a tree is computed from the Gaussian Splatting scene. It will results in two files being created : `tree.pkl`and `buffer.pkl`. The first one contains the tree structure and each node references an entry in the second file which contains the actual data of the Gaussians arranged in a contiguous buffer.

The scene rendered can be changed in the `constants.py`file.
