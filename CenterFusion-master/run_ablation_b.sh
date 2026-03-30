#!/bin/bash
cd /root/autodl-tmp/Baseline/CenterFusion-master

# 检查模型链接
if [ ! -f "models/centerfusion_e60.pth" ]; then
    ln -sf /root/autodl-tmp/Radar-YOLO-3D/CenterFusion-master/models/centerfusion_e60.pth models/centerfusion_e60.pth
fi

echo "Running Ablation B: Radar Weak (1 Sweep)..."
export CUDA_VISIBLE_DEVICES=0
python src/test.py ddd \
    --exp_id ablation_b_radar_1sweep \
    --dataset nuscenes \
    --val_split mini_val \
    --load_model models/centerfusion_e60.pth \
    --pointcloud \
    --radar_sweeps 1 \
    --velocity \
    --nuscenes_att \
    --flip_test

echo "Evaluating Ablation B Results..."
python final_eval.py exp/ddd/ablation_b_radar_1sweep/results_nuscenes_det_mini_val.json
