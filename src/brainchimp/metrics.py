"""
Ref
    - https://karam-nus.github.io/metrics/docs/metrics/segmentation/dice
    - https://en.wikipedia.org/wiki/Hausdorff_distance
    - https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html
    - https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_erosion.html
"""

import numpy as np
from scipy import ndimage


def dice(mask_truth, mask_pred):
    """Overlap of two masks, from 0 (disjoint) to 1 (identical). No unit.

    Any non-zero voxel counts as inside the mask. Two empty masks give 1.
    """
    mask_truth = np.asarray(mask_truth, dtype=bool)
    mask_pred = np.asarray(mask_pred, dtype=bool)
    if mask_truth.shape != mask_pred.shape:
        raise ValueError("Mask have not the same shape")

    sum_t = np.count_nonzero(mask_truth)  # TP + FN
    sum_p = np.count_nonzero(mask_pred)  # TP + FP

    if sum_t == 0 and sum_p == 0:
        return 1

    tp = np.count_nonzero(mask_truth & mask_pred)
    den = sum_t + sum_p  # TP + FN + TP + FP = 2*TP + FN + FP

    return 2 * tp / den


def hd95(mask_truth, mask_pred, voxel_size):
    """95th percentile of the distances between the two mask surfaces, in mm.

    ``voxel_size`` is the size of a voxel along each axis in mm, for example
    ``img.header.get_zooms()[:3]``. Two empty masks give 0; one empty mask gives inf.
    """
    mask_truth = np.asarray(mask_truth, dtype=bool)
    mask_pred = np.asarray(mask_pred, dtype=bool)
    if mask_truth.shape != mask_pred.shape:
        raise ValueError("Mask have not the same shape")

    if len(voxel_size) != mask_truth.ndim:
        raise ValueError("Voxel size dimension do not correspond to mask dimension")

    surface_t = mask_truth & ~ndimage.binary_erosion(mask_truth)
    surface_p = mask_pred & ~ndimage.binary_erosion(mask_pred)

    if not surface_t.any() and not surface_p.any():
        return 0.0

    if not surface_t.any() or not surface_p.any():
        return float("inf")

    distance_to_t = ndimage.distance_transform_edt(~surface_t, sampling=voxel_size)
    distance_to_p = ndimage.distance_transform_edt(~surface_p, sampling=voxel_size)

    distances = np.concatenate((distance_to_p[surface_t], distance_to_t[surface_p]))

    return float(np.percentile(distances, 95))


def volume_error(mask_truth, mask_pred, voxel_size):
    """Signed volume error of the prediction, as (percent of the true volume, cm3).

    Positive when the prediction is too large, negative when it is too small.
    ``voxel_size`` is in mm, as in ``hd95``. Raises ZeroDivisionError if only the
    true mask is empty.
    """
    mask_truth = np.asarray(mask_truth, dtype=bool)
    mask_pred = np.asarray(mask_pred, dtype=bool)
    if mask_truth.shape != mask_pred.shape:
        raise ValueError("Mask have not the same shape")

    if len(voxel_size) != mask_truth.ndim:
        raise ValueError("Voxel size dimension do not correspond to mask dimension")

    vol_t = mask_truth.sum() * np.prod(voxel_size)
    vol_p = mask_pred.sum() * np.prod(voxel_size)

    if vol_t == 0 and vol_p == 0:
        return (0.0, 0.0)

    if vol_t == 0:
        raise ZeroDivisionError

    error_mm3 = vol_p - vol_t
    error_cm3 = error_mm3 / 1000
    error_percent = error_mm3 * 100 / vol_t

    return float(error_percent), float(error_cm3)
