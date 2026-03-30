import json
import argparse
import os

def merge_chunks(save_dir, dataset, version, total_chunks):
    merged_results = []
    base_name = 'save_results_{}{}'.format(dataset, version)
    
    # nuScenes CenterFusion evaluation result is a list of dicts or list of lists?
    # test.py says: json.dump(_to_list(copy.deepcopy(results)), ...)
    # results is a dict {img_id: ...}
    # But json.dump dumps a list? No, _to_list modifies items in place but returns the dict.
    # Wait, json.dump dumps what _to_list returns.
    # Let's check _to_list in test.py
    
    # def _to_list(results):
    #   for img_id in results:
    #     ...
    #   return results
    
    # So it returns a dict.
    # Therefore, we should merge dicts.
    
    merged_results = {}
    
    for i in range(total_chunks):
        fn = '{}_chunk{}.json'.format(base_name, i)
        path = os.path.join(save_dir, fn)
        print('Loading {}...'.format(path))
        if not os.path.exists(path):
            print("Warning: {} does not exist!".format(path))
            continue
            
        with open(path, 'r') as f:
            chunk = json.load(f)
            # chunk is a dict {img_id: [dets]}
            merged_results.update(chunk)
            
    out_path = os.path.join(save_dir, '{}.json'.format(base_name))
    print('Saving merged results to {}...'.format(out_path))
    with open(out_path, 'w') as f:
        json.dump(merged_results, f)
    print('Done.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='nuscenes')
    parser.add_argument('--version', default='')
    parser.add_argument('--total_chunks', type=int, required=True)
    parser.add_argument('--save_dir', required=True)
    args = parser.parse_args()
    
    merge_chunks(args.save_dir, args.dataset, args.version, args.total_chunks)
