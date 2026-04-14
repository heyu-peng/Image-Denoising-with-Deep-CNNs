import sys
sys.path.insert(0, '.')
import os

root_dir = 'E:/phy/deep_learning/out_fig'
files = os.listdir(root_dir)
print('Total files:', len(files))

# find boron files
boron_files = [f for f in files if f.startswith('segrap_') and '_boron.nii.gz' in f]
print('Boron files:', len(boron_files))

# extract prefixes
prefixes = set()
for f in boron_files:
    prefix = f.split('_boron.nii.gz')[0]
    prefixes.add(prefix)
print('Prefixes:', len(prefixes))

samples = []
for prefix in prefixes:
    less_files = [f for f in files if f.startswith(prefix) and '_less_out_n_dose_10B.nii.gz' in f]
    for less_file in less_files:
        parts = less_file.split('_')
        # pattern: segrap_XXXX_Y_less_out_n_dose_10B.nii.gz
        less_index = parts[2]  # Y
        boron_file = f"{prefix}_boron.nii.gz"
        density_file = f"{prefix}_density.nii.gz"
        origin_file = f"{prefix}_{less_index}_origin_out_n_dose_10B.nii.gz"
        if boron_file in files and density_file in files and origin_file in files:
            samples.append({
                'prefix': prefix,
                'less_index': less_index,
                'less': less_file,
                'boron': boron_file,
                'density': density_file,
                'origin': origin_file
            })
print('Total samples found:', len(samples))
if samples:
    print('First sample:', samples[0])
    # verify existence
    print('Files exist:', os.path.exists(os.path.join(root_dir, samples[0]['less'])),
          os.path.exists(os.path.join(root_dir, samples[0]['boron'])),
          os.path.exists(os.path.join(root_dir, samples[0]['density'])),
          os.path.exists(os.path.join(root_dir, samples[0]['origin'])))
