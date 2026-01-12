#!/bin/bash

# Const variable
result_dir="src/datasets/results/gsplat"
pt_dir="pt"

dataset_name="360_v2"
scene_name="garden"
training_name="modif" #"training_opacity_maps_ssim_0_6_factor_32"
data_factor=2

# Construct the result directory path
result_path="${result_dir}/${scene_name}/${training_name}/${pt_dir}"

# Layer Config
use_layers="False"
layers=2  # Set the number of layers you want to train

if [ "$use_layers" = "False" ]; then
  layers=0
fi

# Config
answer="default" # default / mcmc
save_pt=True
# Define arrays for each layer's steps
max_steps_arr=(10000 10000 10000)
save_steps_arr=("10000 10000 10000")
# Generate save_steps_arr and eval_steps_arr dynamically based on max_steps_arr
eval_steps_arr=()
for max_steps in "${max_steps_arr[@]}"; do
  quarter=$((max_steps / 4))
  eval_steps="${quarter} $((quarter * 2)) $((quarter * 3)) ${max_steps}"
  eval_steps_arr+=("$eval_steps")
done

export CUDA_VISIBLE_DEVICES=0
for ((layer_idx=0; layer_idx<=layers; layer_idx++)); do
  # Update data_factor
  if [ $layer_idx -ne 0 ]; then
    data_factor=$((data_factor / 2))
  fi

  # Set steps variables from arrays
  last_max_step=${max_steps_arr[$((layer_idx - 1))]}
  max_steps=${max_steps_arr[$layer_idx]}
  save_steps="${save_steps_arr[$layer_idx]}"
  eval_steps="${eval_steps_arr[$layer_idx]}"

  # Update frozen layer path 
  if [ $layer_idx -eq 0 ]; then
    frozen_layer_path=""
  else
    frozen_layer_path="${result_path}/$((layer_idx - 1))/splats_$((last_max_step - 1)).pt"
  fi

  if [ -n "$frozen_layer_path" ]; then
    python -m src.simple_trainer --dataset_name $dataset_name \
                       --scene_name $scene_name \
                       --training_name $training_name \
                       --config $answer \
                       --max_steps $max_steps \
                       --save_pt $save_pt \
                       --save_steps $save_steps \
                       --eval_steps $eval_steps \
                       --data_factor $data_factor \
                       --use_layers $use_layers \
                       --layer_idx $layer_idx \
                       --layers $layers \
                       --frozen_layer_path $frozen_layer_path
  else
    python -m src.simple_trainer --dataset_name $dataset_name \
                       --scene_name $scene_name \
                       --training_name $training_name \
                       --config $answer \
                       --max_steps $max_steps \
                       --save_pt $save_pt \
                       --save_steps $save_steps \
                       --eval_steps $eval_steps \
                       --data_factor $data_factor \
                       --use_layers $use_layers \
                       --layer_idx $layer_idx \
                       --layers $layers
  fi
done
