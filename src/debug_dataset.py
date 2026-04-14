import sys
sys.path.insert(0, '.')
import os

root_dir = 'E:/phy/deep_learning/out_fig'
files = os.listdir(root_dir)
print('Total files:', len(files))
print('Sample files:', files[:5])

# find boron files
boron_files = [f for f in files if f.startswith('segrap_') and '_boron.nii.gz' in f]
print('Boron files:', len(boron_files), boron_files[:3])

# extract prefixes
prefixes = set()
for f in boron_files:
    prefix = f.split('_boron.nii.gz')[0]
    prefixes.add(prefix)
print('Prefixes:', len(prefixes), list(prefixes)[:5])

# for each prefix, find less files
for prefix in list(prefixes)[:2]:
    less_files = [f for f in files if f.startswith(prefix) and '_less_out_n_dose_10B.nii.gz' in f]
    print(f'Prefix {prefix}: less files {len(less_files)}', less_files[:3])
    # parse less index
    for less_file in less_files[:2]:
        parts = less_file.split('_')
        print('Parts:', parts)
        # pattern: prefix_X_less_out_n_dose_10B.nii.gz
        less_index = parts[-4]
        print('Less index:', less_index)
        boron_file = f"{prefix}_boron.nii.gz"
        density_file = f"{prefix}_density.nii.gz"
        origin_file = f"{prefix}_{less_index}_origin_out_n_dose_10B.nii.gz"
        print('Check existence:', boron_file in files, density_file in files, origin_file in files)
        print('Bor file:', boron_file)
        print('Den file:', density_file)
        print('Org file:', origin_file)
