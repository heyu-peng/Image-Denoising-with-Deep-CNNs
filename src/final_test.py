import sys
sys.path.insert(0, '.')
import torch
from data import MultiChannel3DDataset

def test():
    root_dir = 'E:/phy/deep_learning/out_fig'
    dataset = MultiChannel3DDataset(root_dir, mode='train', image_size=(32,64,64), sigma=0, min_nonzero_ratio=0.1)
    print('Dataset length:', len(dataset))
    print('First sample:', dataset.samples[0])
    
    # load one item
    try:
        noisy, clean = dataset[0]
        print('Successfully loaded sample.')
        print('Noisy shape:', noisy.shape)
        print('Clean shape:', clean.shape)
        print('Noisy dtype:', noisy.dtype)
        print('Clean dtype:', clean.dtype)
        print('Noisy min/max:', noisy.min().item(), noisy.max().item())
        print('Clean min/max:', clean.min().item(), clean.max().item())
        return True
    except Exception as e:
        print('Error:', e)
        return False

if __name__ == '__main__':
    test()
