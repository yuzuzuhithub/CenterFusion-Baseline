#!/bin/bash
cd /root/autodl-tmp/Baseline/CenterFusion-master

echo "Running Custom Evaluation for Ablation A (Vision Only)..."
python final_eval.py exp/ddd/ablation_a_vision_only/results_nuscenes_det_mini_val.json