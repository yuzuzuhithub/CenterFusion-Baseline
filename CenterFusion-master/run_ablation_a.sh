#!/bin/bash
# 切换到项目根目录
cd /root/autodl-tmp/Baseline/CenterFusion-master

# 检查模型链接
if [ ! -f "models/centerfusion_e60.pth" ]; then
    echo "Creating symlink for model..."
    ln -sf /root/autodl-tmp/Radar-YOLO-3D/CenterFusion-master/models/centerfusion_e60.pth models/centerfusion_e60.pth
fi

echo "Running Ablation A: Vision Only..."
export CUDA_VISIBLE_DEVICES=0
python src/test.py ddd \
    --exp_id ablation_a_vision_only \
    --dataset nuscenes \
    --val_split mini_val \
    --load_model models/centerfusion_e60.pth \
    --flip_test

echo "Running Custom Evaluation..."
python final_eval.py exp/ddd/ablation_a_vision_only/results_nuscenes_det_mini_val.json
