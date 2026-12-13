import nibabel as nib
import numpy as np
import polars as pl

from brainchimp.benchmarking import loss_function
from brainchimp.utils import print_bar

VOL_DIFF = 17.58
SCALE = VOL_DIFF ** (1 / 3)
BAR_TITLE = "mindgrab evaluation"


def evaluate():
    df = pl.read_parquet("data/complete_dataset.parquet")[:]

    losses = {}
    for species in df["species"].unique().to_list():
        losses[species] = {"without_scaling": [], "with_scaling": []}

    total = len(df)
    print_bar(0, total, title=BAR_TITLE)

    for i, row in enumerate(df.iter_rows(named=True)):
        img = nib.load(row["img_path"])
        truth = nib.load(row["mask_path"])
        species = row["species"]

        losses[species]["without_scaling"].append(loss_function(img, truth, scale=1.0))
        losses[species]["with_scaling"].append(loss_function(img, truth, scale=SCALE))

        print_bar(i + 1, total, title=BAR_TITLE)

    for species, results in losses.items():
        print("\n", len(results["without_scaling"]), species)
        print("\t", "dice without scaling :", round(np.mean(results["without_scaling"]), 3))
        print("\t", "dice with scaling    :", round(np.mean(results["with_scaling"]), 3))


if __name__ == "__main__":
    print(f"scale: {SCALE:.4F}")
    evaluate()
