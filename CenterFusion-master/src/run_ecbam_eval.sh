#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# Ensure we are in src
if [ ! -d "lib" ]; then
    echo "Please run from src directory"
    exit 1
fi

EXP_ID="centerfusion_ablation_only_ecbam"
# Using 8 chunks to parallelize validation
TOTAL_CHUNKS=8

echo "Evaluating $EXP_ID with ECBAM enabled on mini_val using $TOTAL_CHUNKS parallel chunks..."
echo "This should speed up inference by ~8x."

pids=""

for ((i=0; i<$TOTAL_CHUNKS; i++)); do
    echo "Starting chunk $i/$TOTAL_CHUNKS"
    python test.py ddd \
        --exp_id $EXP_ID \
        --dataset nuscenes \
        --val_split mini_val \
        --num_workers 2 \
        --chunk_id $i \
        --total_chunks $TOTAL_CHUNKS &
    pids="$pids $!"
done

echo "Waiting for all chunks to finish..."
wait $pids
echo "All chunks finished."

# Merge results
echo "Merging results..."
python merge_results.py \
    --dataset nuscenes \
    --save_dir ../exp/ddd/$EXP_ID \
    --total_chunks $TOTAL_CHUNKS

# Run evaluation
echo "Running final evaluation on merged results..."
cd ..
python final_eval.py "exp/ddd/$EXP_ID/save_results_nuscenes.json"
