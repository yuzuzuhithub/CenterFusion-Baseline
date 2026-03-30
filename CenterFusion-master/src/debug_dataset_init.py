from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import _init_paths
from opts import opts
from dataset.dataset_factory import dataset_factory
import sys

def debug_dataset():
    print("Parsing opts...")
    opt = opts().parse()
    # Force some defaults for test
    opt.task = 'ddd'
    opt.dataset = 'nuscenes'
    opt.test_dataset = 'nuscenes'
    opt.val_split = 'mini_val'
    
    print("Updating dataset info...")
    Dataset = dataset_factory[opt.test_dataset]
    opt = opts().update_dataset_info_and_set_heads(opt, Dataset)
    
    print("Initializing dataset...")
    try:
        dataset = Dataset(opt, 'mini_val')
        print("Dataset initialized successfully!")
        print("Number of images:", len(dataset))
    except Exception as e:
        print("Dataset initialization failed with error:", e)
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    debug_dataset()