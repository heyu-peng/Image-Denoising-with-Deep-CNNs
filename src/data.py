import os
import torch
import torch.utils.data as td
import torchvision as tv
import pandas as pd
import numpy as np
from PIL import Image
from load_nii import load_nii_gz_file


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
    Assumes each2 each file is a .npy file containing a 3D array of shape (D, H, W, C).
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


class MultiChannel3DDataset(td.Dataset):
    """
    Dataset for 3D multi-channel input (less, boron, density) and single-channel output (origin).
    Files are NIfTI (.nii.gz) in the specified root_dir.
    Input: three channels: less, boron, density.
    Output: one channel: origin.
    Automatically pairs files based on prefix and less_index.
    Supports train/test split via random partition.
    """
    def __init__(self, root_dir, mode='train', image_size=(32, 180, 180), sigma=30, min_nonzero_ratio=0.1):
        super(MultiChannel3DDataset, self).__init__()
        self.mode = mode
        self.image_size = image_size  # (depth, height, width)
        self.sigma = sigma
        self.min_nonzero_ratio = min_nonzero_ratio
        self.root_dir = root_dir  # directly use root_dir, no subdirectory mode
        self.files = os.listdir(self.root_dir)
        self.samples = self._build_sample_list()
        # split samples into train/test (80%/20%)
        self._split_samples()

    def _build_sample_list(self):
        samples = []
        # collect all prefixes (segrap_XXXX)
        prefixes = set()
        for f in self.files:
            if f.startswith('segrap_') and '_boron.nii.gz' in f:
                prefix = f.split('_boron.nii.gz')[0]
                prefixes.add(prefix)
        for prefix in prefixes:
            # find all less files for this prefix
            less_files = [f for f in self.files if f.startswith(prefix) and '_less_out_n_dose_10B.nii.gz' in f]
            for less_file in less_files:
                # extract less_index (the number between prefix and 'less')
                parts = less_file.split('_')
                # pattern: prefix_X_less_out_n_dose_10B.nii.gz
                less_index = parts[2]  # e.g., '0'
                boron_file = f"{prefix}_boron.nii.gz"
                density_file = f"{prefix}_density.nii.gz"
                origin_file = f"{prefix}_{less_index}_origin_out_n_dose_10B.nii.gz"
                # ensure all files exist
                if boron_file in self.files and density_file in self.files and origin_file in self.files:
                    samples.append({
                        'prefix': prefix,
                        'less_index': less_index,
                        'less': less_file,
                        'boron': boron_file,
                        'density': density_file,
                        'origin': origin_file
                    })
        return samples

    def _split_samples(self):
        total = len(self.samples)
        np.random.seed(42)
        indices = np.random.permutation(total)
        train_size = int(0.8 * total)
        if self.mode == 'train':
            self.samples = [self.samples[i] for i in indices[:train_size]]
        else:
            self.samples = [self.samples[i] for i in indices[train_size:]]

    def __len__(self):
        return len(self.samples)

    def __repr__(self):
        return "MultiChannel3DDataset(mode={}, image_size={}, sigma={}, samples={})". \
            format(self.mode, self.image_size, self.sigma, len(self.samples))

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # load three input volumes
        less_path = os.path.join(self.root_dir, sample['less'])
        boron_path = os.path.join(self.root_dir, sample['boron'])
        density_path = os.path.join(self.root_dir, sample['density'])
        origin_path = os.path.join(self.root_dir, sample['origin'])

        less_data, _, _ = load_nii_gz_file(less_path)
        boron_data, _, _ = load_nii_gz_file(boron_path)
        density_data, _, _ = load_nii_gz_file(density_path)
        origin_data, _, _ = load_nii_gz_file(origin_path)

        # shape: (D, H, W) for each
        # convert to torch tensors
        less_t = torch.from_numpy(less_data).float()
        boron_t = torch.from_numpy(boron_data).float()
        density_t = torch.from_numpy(density_data).float()
        origin_t = torch.from_numpy(origin_data).float()

        # stack inputs along channel dimension: (3, D, H, W)
        input_volume = torch.stack([less_t, boron_t, density_t], dim=0)
        output_volume = origin_t.unsqueeze(0)  # (1, D, H, W)

        # normalize to [-1, 1] (optional, but keep consistency)
        input_volume = (input_volume - 0.5) / 0.5
        output_volume = (output_volume - 0.5) / 0.5

        # add noise to input (if sigma > 0)
        noisy_input = input_volume + 2 / 255 * self.sigma * torch.randn(input_volume.shape)
        return noisy_input, output_volume
