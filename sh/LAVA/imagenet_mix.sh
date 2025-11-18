#!/bin/bash

export CUDA_VISIBLE_DEVICES=3

log_root="log"

log_subdir="LAVA"

data_set="imagenet_mix"

log_dir="${log_root}/${log_subdir}/${data_set}"

mkdir -p "$log_dir"

timestamp=$(date +"%m%d_%H%M")

ablation=""

log_file="${log_dir}/${ablation}_${timestamp}.log"

echo "Running: python main.py"
echo "Logging to: $log_file"
python main.py --config configs/LAVA/imagenet_mix.json 2>&1 | tee -a "$log_file"