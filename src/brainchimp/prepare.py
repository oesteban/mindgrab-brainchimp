import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import polars as pl

from brainchimp.conform import conform
from brainchimp.meshnet import normalize
from brainchimp.utils import print_bar

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/complete_dataset.parquet"


def prepare(scale, print_stats=False):
    output_dir = ROOT / "data/cache" / f"s{scale:.2f}"
    output_dir.mkdir(parents=True, exist_ok=True)

    img_paths = []
    mask_paths = []

    df = pl.read_parquet(DATASET)

    # removed rows without mask (manually moved bad mask)
    exists = [(ROOT / p).exists() for p in df["mask_path"]]
    df = df.filter(pl.Series(exists))

    # print stats
    if print_stats:
        print("nb of remaining masks: ", sum(exists), "/", len(exists))
        print("nb of mulatta        : ", df.filter(df["species"] == "mulatta").height)
        print("nb of fascicularis   : ", df.filter(df["species"] == "fascicularis").height)
        print()

    total = df.height
    print_bar(0, total)

    for i, row in enumerate(df.iter_rows(named=True)):
        # conform img and mask
        img = conform(nib.load(ROOT / row["img_path"]), scale=scale, order=1)
        mask = conform(nib.load(ROOT / row["mask_path"]), scale=scale, order=0)

        # get data
        img_data = np.round(normalize(img.get_fdata(dtype=np.float32)) * 255).astype(np.uint8)
        mask_data = (mask.get_fdata() > 0).astype(np.uint8)

        # prepare directories and path
        subject = row["subject_id"]
        site_dir = output_dir / row["site"]
        site_dir.mkdir(parents=True, exist_ok=True)
        prepared_img_path = site_dir / f"{subject}_T1w.nii.gz"
        prepared_mask_path = site_dir / f"{subject}_mask.nii.gz"

        # save the conformed img
        img_out = nib.Nifti1Image(img_data, img.affine, img.header.copy())
        img_out.set_data_dtype(np.uint8)
        nib.save(img_out, prepared_img_path)
        img_paths.append(str(prepared_img_path.relative_to(ROOT)))

        # save the conformed mask
        mask_out = nib.Nifti1Image(mask_data, mask.affine, mask.header.copy())
        mask_out.set_data_dtype(np.uint8)
        nib.save(mask_out, prepared_mask_path)
        mask_paths.append(str(prepared_mask_path.relative_to(ROOT)))

        # print the progress bar
        print_bar(i + 1, total, title="prepare")

    # add new path to dataset and save a new one
    df = df.with_columns(
        pl.Series("cache_img_path", img_paths),
        pl.Series("cache_mask_path", mask_paths),
    )
    df.write_parquet(ROOT / "data/train.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=2.6)
    args = parser.parse_args()

    prepare(scale=args.scale, print_stats=True)
