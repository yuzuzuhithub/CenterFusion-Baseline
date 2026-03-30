#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4

EXP_ID="centerfusion_ablation_only_ecbam"
NUM_CHUNKS=4

echo "Starting fast parallel evaluation for $EXP_ID with $NUM_CHUNKS chunks..."

for ((i=0; i<$NUM_CHUNKS; i++)); do
    echo "Starting chunk $i..."
    python test.py ddd \
        --exp_id $EXP_ID \
        --dataset nuscenes \
        --val_split mini_val \
        --load_model ../exp/ddd/centerfusion_ablation_only_ecbam/model_last.pth \
        --pointcloud \
        --radar_sweeps 1 \
        --velocity \
        --nuscenes_att \
        --flip_test \
        --chunk_id $i \
        --total_chunks $NUM_CHUNKS \
        --print_iter 20 \
        --save_results &
done

wait
echo "All inference chunks finished."

echo "Combining chunk results..."
# combine_results.py is in the current directory (src/)
python combine_results.py $EXP_ID

echo "Inference finished. Calculating metrics..."

cd ..
# Run evaluation
python final_eval.py exp/ddd/$EXP_ID/results_nuscenes_det_mini_val.json > ecbam_metrics_fast.txt 2>&1

cat ecbam_metrics_fast.txt
