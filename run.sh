#!/bin/bash

# Activate the conda environment
conda activate gsplat

# Set the CUDA device
export CUDA_VISIBLE_DEVICES=0

# Define the module names
SERVER_MODULE_NAME=src.network.server
CLIENT_MODULE_NAME=src.application

# Execute the Python scripts in a subshell to trap different processes
# Terminated everything on ctrl+c pressed
(
  trap 'kill 0' SIGINT; \
  (start bash --login -c "source activate gsplat; python -m $CLIENT_MODULE_NAME ; exec bash") & \
  (start bash --login -c "source activate gsplat; python -m $SERVER_MODULE_NAME default ; exec bash") & \
  wait
)