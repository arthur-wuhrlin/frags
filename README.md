# Distributed Gsplats

## Prerequisites
- **Nvidia CUDA toolkit 12.4 required**
- Tested with Python 3.12.8, pytorch-cuda 12.4.

## Installation
1. Clone the repository:
  ```bash
  git clone https://github.com/yourusername/hybrid_rendering.git --recursive
  cd hybrid_rendering
  ```
2. Create env
  ```bash
  conda create --name gsplat 
  conda install pip
  # Isolate torch and fused-ssim installation that cause problems
  # For Windows; see (Pytorch website)[https://pytorch.org/get-started/locally/] for other platforms
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

  pip install git+https://github.com/rahul-goel/fused-ssim/ --no-build-isolation
  pip install -r requirements.txt
  cd ./deps/gsplat
  pip install .
  ```

## Usage
1. Train the model:
  ```bash
  bash train.py
  ```
2. Run the code
  ```bash
  bash run.py
  ```