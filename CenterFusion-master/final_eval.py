import json
import os
import sys

# Add src/ to path
src_path = os.path.abspath("src")
if src_path not in sys.path:
    sys.path.append(src_path)

from nuscenes.nuscenes import NuScenes
from nuscenes.eval.detection.evaluate import DetectionEval
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.detection.data_classes import DetectionBox

# Path to results
if len(sys.argv) > 1:
    RESULT_PATH = sys.argv[1]

print(f"Reading results from {RESULT_PATH}...")
with open(RESULT_PATH) as f:
    res_data = json.load(f)
TARGET_TOKENS = set(res_data['results'].keys())
print(f"Total prediction samples: {len(TARGET_TOKENS)}")

def custom_load_gt(nusc, eval_split, box_cls, verbose=False):
    print(f"[Custom] Loading GT for {len(TARGET_TOKENS)} samples matching predictions...")
    
    # Ensure correct box class
    if box_cls.__name__ == 'DetectionBox':
        attribute_map = {a['token']: a['name'] for a in nusc.attribute}
    else:
        attribute_map = {}
        
    all_annotations = EvalBoxes()
    
    # Iterate over target tokens only
    for sample_token in TARGET_TOKENS:
        try:
            sample = nusc.get('sample', sample_token)
        except KeyError:
            print(f"Warning: Token {sample_token} missing in DB")
            continue
            
        sample_annotation_tokens = sample['anns']
        sample_boxes = []
        for sample_annotation_token in sample_annotation_tokens:
            sample_annotation = nusc.get('sample_annotation', sample_annotation_token)
            
            # Manual get_label logic
            # Get category from instance
            instance_token = sample_annotation['instance_token']
            instance = nusc.get('instance', instance_token)
            category_token = instance['category_token']
            cat_name = nusc.get('category', category_token)['name']
            
            detection_name = None
            if 'vehicle.car' in cat_name or 'vehicle.emergency' in cat_name: detection_name = 'car'
            elif 'truck' in cat_name: detection_name = 'truck'
            elif 'bus' in cat_name: detection_name = 'bus'
            elif 'trailer' in cat_name: detection_name = 'trailer'
            elif 'construction' in cat_name and 'vehicle' in cat_name: detection_name = 'construction_vehicle'
            elif 'pedestrian' in cat_name: detection_name = 'pedestrian'
            elif 'motorcycle' in cat_name: detection_name = 'motorcycle'
            elif 'bicycle' in cat_name: detection_name = 'bicycle'
            elif 'trafficcone' in cat_name: detection_name = 'traffic_cone'
            elif 'barrier' in cat_name: detection_name = 'barrier'
            
            if detection_name is None:
                continue
                
            attribute_name = ''
            if len(sample_annotation['attribute_tokens']) > 0:
                attribute_name = attribute_map[sample_annotation['attribute_tokens'][0]]

            if box_cls.__name__ == 'DetectionBox':
                # detection_name, attribute_name = box_cls.get_label(sample_annotation) # ORIGINAL - broken
                pass
                
                # Check logic
                if attribute_name is None:
                    continue
                
                sample_boxes.append(
                    box_cls(
                        sample_token=sample_token,
                        translation=sample_annotation['translation'],
                        size=sample_annotation['size'],
                        rotation=sample_annotation['rotation'],
                        velocity=nusc.box_velocity(sample_annotation['token'])[:2],
                        ego_translation=(0.0, 0.0, 0.0),
                        num_pts=-1,
                        detection_name=detection_name,
                        detection_score=-1.0, 
                        attribute_name=attribute_name
                    )
                )
        all_annotations.add_boxes(sample_token, sample_boxes)
        
    print(f"[Custom] Loaded unique samples: {len(all_annotations.sample_tokens)}")
    return all_annotations

# --- MONKEY PATCHING ---
import nuscenes.eval.common.loaders as loaders
loaders.load_gt = custom_load_gt

import nuscenes.eval.detection.evaluate as eval_mod
eval_mod.load_gt = custom_load_gt
print("Monkey patching complete.")
# -----------------------

def run_eval():
    dataroot = "/root/autodl-tmp/Radar-YOLO-3D/CenterFusion-master/data/nuscenes/"
    version = "v1.0-trainval"
    
    print(f"Initializing NuScenes {version}...")
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    
    cfg = config_factory('detection_cvpr_2019')
    # output_dir based on result path
    import os
    output_dir = os.path.join(os.path.dirname(RESULT_PATH), 'eval_output')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print(f"Starting evaluation... Output dir: {output_dir}")
    nusc_eval = DetectionEval(nusc, config=cfg, result_path=RESULT_PATH, eval_set='mini_val', output_dir=output_dir, verbose=True)
    
    # Disable plots to avoid FileNotFoundError for missing PCDs
    metrics = nusc_eval.main(plot_examples=0, render_curves=False)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)

if __name__ == "__main__":
    try:
        run_eval()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error during evaluation: {e}")
