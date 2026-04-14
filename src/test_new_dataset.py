import sys
sys.path.insert(0, '.')
import torch
from data import MultiChannel3DDataset

def test():
    root_dir = 'E:/phy/deep_learning/out_fig'
    dataset = MultiChannel3DDataset(root_dir, mode='train', image_size=(32,64,64), sigma=0, min_nonzero_ratio=0.1)
    print('Dataset length:', len(dataset))
    print('First sample info:', dataset.samples[0])
    
    # load one item
    noisy, clean = dataset[0]
    print('Noisy shape:', noisy.shape)
    print('Clean shape:', clean.shape)
    print('Noisy range:', noisy.min().item(), noisy.max().item())
    print('Clean range:', clean.min().item(), clean.max().item())
    
    # check sparsity
    nonzero_noisy = (noisy.abs() > 0).sum().item()
    total_noisy = noisy.numel()
    print('Noisy nonzero ratio:', nonzero_noisy / total_noisy)
    
    nonzero_clean = (clean.abs() > 0).sum().item()
    total_clean = clean.numel()
    print('Clean nonzero ratio:', nonzero_clean / total_clean)
    
    # verify channels
    print('Input channels:', dataset.samples[0]['less'], dataset.samples[0]['boron'], dataset.samples[0]['density'])
    print('Output channel:', dataset.samples[0]['origin'])
    
    return True

if __name__ == '__main__':
    test()
