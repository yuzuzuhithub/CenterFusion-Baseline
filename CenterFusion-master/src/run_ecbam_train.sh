#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# Ensure we are in src
if [ ! -d "lib" ]; then
    echo "Please run from src directory"
    exit 1
fi

EXP_ID="centerfusion_ablation_only_ecbam"

# Set -e to stop if training fails
set -e

# Disable python buffering and set visible cuda device
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "Starting training for $EXP_ID with ECBAM enabled..."

# Train for 25 epochs
# Fine-tuning from pretrained model on mini_train
# Using radar_sweeps 1 due to missing 6-sweep training annotations
# Now retrying batch_size 16 since test.py (1GB overhead) is killed
# Added print_iter to see progress
python main.py ddd \
    --exp_id $EXP_ID \
    --batch_size 16 \
    --lr 6.25e-5 \
    --gpus 0 \
    --num_workers 4 \
    --num_epochs 25 \
    --lr_step 20 \
    --save_point 25 \
    --dataset nuscenes \
    --train_split mini_train \
    --val_split mini_val \
    --pointcloud \
    --radar_sweeps 1 \
    --velocity \
    --nuscenes_att \
    --load_model ../models/centerfusion_e60.pth \
    --val_intervals 25 \
    --skip_first 0 \
    --print_iter 20

echo "Training finished. Running evaluation..."

# Run inference on mini_val
python test.py ddd \
    --exp_id $EXP_ID \
    --dataset nuscenes \
    --val_split mini_val \
    --load_model ../exp/ddd/$EXP_ID/model_last.pth \
    --pointcloud \
    --radar_sweeps 1 \
    --velocity \
    --nuscenes_att \
    --flip_test

echo "Inference finished. Calculating metrics..."

cd ..
# Run evaluation
python final_eval.py exp/ddd/$EXP_ID/results_nuscenes_det_mini_val.json > ecbam_metrics.txt 2>&1

cat ecbam_metrics.txt
