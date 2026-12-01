from pathlib import Path

import brainchop as bc
import nibabel as nib
import nibabel.processing

from .conform import unconform
from .metrics import dice

ROOT = Path.cwd()
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
ROUND = 2


def get_predict_mask(img):
    labels = bc.segment(bc.load(img), "mindgrab")
    affine = nib.Nifti1Header(binaryblock=labels.header[:348]).get_best_affine()
    mask = nib.Nifti1Image(labels.data.numpy(), affine)
    return unconform(mask, nib.load(img), 1).get_fdata() > 0


def loss_function(img_to_segment, truth_segementation):
    mask_predicted = get_predict_mask(img_to_segment)
    mask_truth = nib.load(truth_segementation).get_fdata() > 0  # type: ignore
    return round(dice(mask_truth, mask_predicted), ROUND)


if __name__ == "__main__":
    mb = DATA / "nmt/tpl-NMT31Sym_res-1_T1w.nii.gz"
    mb_mask = DATA / "nmt/tpl-NMT31Sym_res-1_desc-brain_mask.nii.gz"
    mb_cmask = OUTPUTS / "mb_mask.nii.gz"

    # manually from disk
    img_mb_mask = nib.load(mb_mask).get_fdata() > 0  # type: ignore
    img_mb_cmask = nib.load(mb_cmask).get_fdata() > 0  # type: ignore
    print(round(dice(img_mb_mask, img_mb_cmask), ROUND))

    # automated on the go
    print(loss_function(mb, mb_mask))
