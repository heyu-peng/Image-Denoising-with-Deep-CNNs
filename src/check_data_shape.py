import sys
sys.path.insert(0, '.')
from load_nii import load_nii_gz_file
import os

root_dir = 'E:/phy/deep_learning/out_fig'
less_path = os.path.join(root_dir, 'segrap_0000_0_less_out_n_dose_10B.nii.gz')
data, affine, header = load_nii_gz_file(less_path)
print('Less data shape:', data.shape)
print('Affine:', affine)
boron_path = os.path.join(root_dir, 'segrap_0000_boron.nii.gz')
boron_data, _, _ = load_nii_gz_file(boron_path)
print('Boron data shape:', boron_data.shape)
density_path = os.path.join(root_dir, 'segrap_0000_density.nii.gz')
density_data, _, _ = load_nii_gz_file(density_path)
print('Density data shape:', density_data.shape)
origin_path = os.path.join(root_dir, 'segrap_0000_0_origin_out_n_dose_10B.nii.gz')
origin_data, _, _ = load_nii_gz_file(origin_path)
print('Origin data shape:', origin_data.shape)
