#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
cd src
EXP_ID="centerfusion_ablation_only_ecbam"
python test.py ddd \
    --exp_id $EXP_ID \
    --dataset nuscenes \
    --val_split mini_val \
    --num_workers 0 \
    --chunk_id 0 \
    --total_chunks 8 \
    --save_results