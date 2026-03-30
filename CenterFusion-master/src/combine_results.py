import _init_paths
import os
import json
import io
import sys
import glob

# Add support for lib if running from src
from opts import opts
from dataset.dataset_factory import dataset_factory

def combine_results(exp_id):
    # Setup opts
    # Mock args to satisfy CenterFusion opts.parse() and dataset init
    args = ['ddd', '--exp_id', exp_id, 
                '--dataset', 'nuscenes', '--val_split', 'mini_val', 
                '--pointcloud', '--radar_sweeps', '1', 
                '--velocity', '--nuscenes_att']
    
    # Pass args directly to parse instead of hacking sys.argv
    opt = opts().parse(args)
    
    Dataset = dataset_factory[opt.dataset]
    opt = opts().update_dataset_info_and_set_heads(opt, Dataset)
    
    # Initialize dataset
    print(f"Loading dataset metadata (split='{opt.val_split}')...")
    try:
        dataset = Dataset(opt, split=opt.val_split)
    except Exception as e:
        print(f"Error initializing dataset: {e}")
        return

    # Load chunk files
    chunk_pattern = os.path.join(opt.save_dir, 'save_results_nuscenes_chunk*.json')
    files = sorted(glob.glob(chunk_pattern))
    print(f"Found {len(files)} chunk files matching {chunk_pattern}")
    
    if len(files) == 0:
        print("No chunk files found! Ensure test.py chunking ran properly.")
        return

    merged_results = {}
    for f_path in files:
        print(f"Merging {f_path}...")
        try:
            with open(f_path, 'r') as f:
                data = json.load(f)
                # data is expected to be {img_id: [dets]}
                # Ensure keys are converted to int (CenterFusion image IDs are ints)
                for k, v in data.items():
                    merged_results[int(k)] = v
        except Exception as e:
            print(f"Error loading {f_path}: {e}")

    print(f"Total merged images: {len(merged_results)}")
    
    # Convert to NuScenes Eval format
    print("Converting to NuScenes format...")
    # This generates the {'meta': ..., 'results': ...} structure
    final_json = dataset.convert_eval_format(merged_results)
    
    output_file = os.path.join(opt.save_dir, 'results_nuscenes_det_mini_val.json')
    try:
        with open(output_file, 'w') as f:
            json.dump(final_json, f)
        print(f"Saved merged and converted results to {output_file}")
    except Exception as e:
        print(f"Error saving results: {e}")

if __name__ == "__main__":
    # We must grab exp_id before overwriting sys.argv
    target_exp_id = "centerfusion_ablation_only_ecbam"
    # Simple check if run with an argument
    # But sys.argv is tricky because I overwrite it inside.
    # Actually, sys.argv is available here.
    if len(sys.argv) > 1:
        target_exp_id = sys.argv[1]
    
    combine_results(target_exp_id)
