#!/bin/bash
cd /root/autodl-tmp/Baseline/CenterFusion-master

# 检查模型链接
if [ ! -f "models/centerfusion_e60.pth" ]; then
    ln -sf /root/autodl-tmp/Radar-YOLO-3D/CenterFusion-master/models/centerfusion_e60.pth models/centerfusion_e60.pth
fi

# 注意：由于您的数据集中只有 annotations 和 annotations_6sweeps
# 这里我们将 Baseline 设置为 6 sweeps (原始要求为 3 sweeps，但数据缺失)
echo "Running Baseline: Fusion (6 Sweeps)..."
export CUDA_VISIBLE_DEVICES=0
python src/test.py ddd \
    --exp_id baseline_fusion_6sweeps \
    --dataset nuscenes \
    --val_split mini_val \
    --load_model models/centerfusion_e60.pth \
    --pointcloud \
    --radar_sweeps 6 \
    --velocity \
    --nuscenes_att \
    --flip_test

echo "Evaluating Baseline Results..."
python final_eval.py exp/ddd/baseline_fusion_6sweeps/results_nuscenes_det_mini_val.json
