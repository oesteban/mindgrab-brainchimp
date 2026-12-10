"""
Ref
    - https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
    - https://numpy.org/doc/stable/reference/generated/numpy.argwhere.html
"""

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class MacaqueDataset(Dataset):
    def __init__(self, table, crop=None):
        self.rows = table.select("cache_img_path", "cache_mask_path").to_dicts()
        self.crop = crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        img = nib.load(row["cache_img_path"]).get_fdata(dtype=np.float32)  # type: ignore
        mask = nib.load(row["cache_mask_path"]).get_fdata().astype(np.int64)  # type: ignore

        X = img / 255.0
        img_size = img.shape[0]
        crop_size = self.crop

        # crop volume to reduce memory usage
        if crop_size is not None and crop_size > 0 and crop_size < img_size:
            left_limit = crop_size // 2
            right_limit = img_size - crop_size + left_limit
            brain_voxels = np.argwhere(mask > 0)

            valid_centers = brain_voxels[
                np.all(brain_voxels >= left_limit, axis=1)
                & np.all(brain_voxels < right_limit + 1, axis=1)
            ]
            nb_valid_center = len(valid_centers)

            if nb_valid_center > 0 and np.random.random() < (3 / 4):
                center = valid_centers[np.random.randint(nb_valid_center)]
            else:
                center = np.array(
                    [np.random.randint(left_limit, right_limit + 1) for _ in range(3)]
                )

            start = center - left_limit
            end = start + crop_size
            slices = tuple(slice(start[i], end[i]) for i in range(3))

            X = X[slices]
            mask = mask[slices]

        X = torch.from_numpy(np.ascontiguousarray(X)).unsqueeze(0)
        y = torch.from_numpy(np.ascontiguousarray(mask))

        return X, y
