import os
import torch
import torch.utils.data as td
import torchvision as tv
import pandas as pd
import numpy as np
from PIL import Image


class NoisyBSDSDataset(td.Dataset):
    """
    Dataset for 2D image denoising (original).
    """

    def __init__(self, root_dir, mode='train', image_size=(180, 180), sigma=30):
        super(NoisyBSDSDataset, self).__init__()
        self.mode = mode
        self.image_size = image_size
        self.sigma = sigma
        self.images_dir = os.path.join(root_dir, mode)
        self.files = os.listdir(self.images_dir)

    def __len__(self):
        return len(self.files)

    def __repr__(self):
        return "NoisyBSDSDataset(mode={}, image_size={}, sigma={})". \
            format(self.mode, self.image_size, self.sigma)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.files[idx])
        clean = Image.open(img_path).convert('RGB')
        # random crop
        i = np.random.randint(clean.size[0] - self.image_size[0])
        j = np.random.randint(clean.size[1] - self.image_size[1])

        clean = clean.crop([i, j, i+self.image_size[0], j+self.image_size[1]])
        transform = tv.transforms.Compose([
            # convert it to a tensor
            tv.transforms.ToTensor(),
            # normalize it to the range [−1, 1]
            tv.transforms.Normalize((.5, .5, .5), (.5, .5, .5))
        ])
        clean = transform(clean)

        noisy = clean + 2 / 255 * self.sigma * torch.randn(clean.shape)
        return noisy, clean


class Noisy3DDataset(td.Dataset):
    """
    Dataset for 3D volume denoising.
    Assumes each file is a .npy file containing a 3D array of shape (D, H, W, C).
    """

    def __init__(self, root_dir, mode='train', image_size=(32, 180, 180), sigma=30):
        super(Noisy3DDataset, self).__init__()
        self.mode = mode
        self.image_size = image_size  # (depth, height, width)
        self.sigma = sigma
        self.images_dir = os.path.join(root_dir, mode)
        self.files = os.listdir(self.images_dir)

    def __len__(self):
        return len(self.files)

    def __repr__(self):
        return "Noisy3DDataset(mode={}, image_size={}, sigma={})". \
            format(self.mode, self.image_size, self.sigma)

    def __getitem__(self, idx):
        file_path = os.path.join(self.images_dir, self.files[idx])
        # load numpy array
        volume = np.load(file_path)  # shape (D, H, W, C)
        # convert to torch tensor
        volume = torch.from_numpy(volume).float()
        # permute to (C, D, H, W)
        volume = volume.permute(3, 0, 1, 2)
        
        # random crop
        D, H, W = self.image_size
        d_start = np.random.randint(volume.shape[1] - D)
        h_start = np.random.randint(volume.shape[2] - H)
        w_start = np.random.randint(volume.shape[3] - W)
        
        clean = volume[:, d_start:d_start+D, h_start:h_start+H, w_start:w_start+W]
        # normalize to [-1, 1]
        clean = (clean - 0.5) / 0.5
        
        # add noise
        noisy = clean + 2 / 255 * self.sigma * torch.randn(clean.shape)
        return noisy, clean
