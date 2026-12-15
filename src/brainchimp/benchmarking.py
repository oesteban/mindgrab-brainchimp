from pathlib import Path

import brainchop as bc
import nibabel as nib
import nibabel.processing
import numpy as np
from tinygrad import Tensor

from .conform import conform, unconform
from .metrics import dice

ROOT = Path.cwd()
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
ROUND = 4


def get_predict_mask(img, scale=1.0):
    conformed = conform(img, scale, order=1)

    data = conformed.get_fdata(dtype=np.float32)
    header = conformed.header.copy()
    header.set_data_dtype(np.uint8)
    header["vox_offset"] = 352
    volume = bc.Volume(Tensor(data), header.binaryblock + b"\0" * 4)

    labels = bc.segment(volume, "mindgrab")

    mask = nib.Nifti1Image(labels.data.numpy(), conformed.affine)
    return unconform(mask, img, scale).get_fdata() > 0


def loss_function(img_to_segment, truth_segementation, scale=1.0):
    mask_truth = truth_segementation.get_fdata() > 0
    mask_predicted = get_predict_mask(img_to_segment, scale)
    return round(dice(mask_truth, mask_predicted), ROUND)


if __name__ == "__main__":
    mb = nib.load(DATA / "nmt/tpl-NMT31Sym_res-1_T1w.nii.gz")
    mb_mask = nib.load(DATA / "nmt/tpl-NMT31Sym_res-1_desc-brain_mask.nii.gz")
    mb_cmask = nib.load(OUTPUTS / "mb_mask.nii.gz")

    # manually from disk
    dice1 = round(dice(mb_mask.get_fdata() > 0, mb_cmask.get_fdata() > 0), ROUND)  # type: ignore
    print(dice1)

    # automated on the go
    dice2 = loss_function(mb, mb_mask)
    print(dice2)

    # difference
    print(f"diff: {(abs(dice1 - dice2) * 100 / dice1):.2f} %")
