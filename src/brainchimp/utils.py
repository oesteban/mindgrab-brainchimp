"""
Ref
    - https://docs.pyvista.org/api/readers/_autosummary/pyvista.niftireader
    - https://www.analyticsvidhya.com/blog/2024/07/how-to-use-pyvista-for-interactive-3d-medical-visualizations/
"""

import ants
import nibabel as nib
import nibabel.processing
import numpy as np
import pyvista as pv


def print_img(img):
    data = img.get_fdata()

    print()
    print("shape            : ", data.shape)
    print("orientation      : ", nib.aff2axcodes(img.affine))
    print("voxel_size [mm]  : ", img.header.get_zooms())
    print("data type        : ", data.dtype)
    print("range            : ", data.min(), "->", data.max())
    print(img.affine)


def plot_img(img):
    if isinstance(img, str):
        data = pv.get_reader(img).read()
    else:
        arr = np.asarray(img.get_fdata(), dtype=np.float32)
        data = pv.ImageData(dimensions=arr.shape, spacing=img.header.get_zooms()[:3])
        data.point_data["values"] = arr.flatten(order="F")

    pl = pv.Plotter()
    pl.add_volume(data, cmap="gray", opacity="sigmoid", shade=True)
    pl.set_background("black")
    pl.show()


def print_bar(current, total, width=30, title="progress"):
    ratio = current / total
    filled = int(width * ratio)
    bar = "█" * filled + "░" * (width - filled)
    print(f"\r{title}: |{bar}| {ratio * 100:.0f} %", end="", flush=True)
    if ratio == 1:
        print()


def plot_mid_slice(ants_img):
    ants.plot(ants_img, axis=2, slices=(0.5,), figsize=3)


def plot_multiple_slice(ants_img, mask, title=None):
    ants.plot(
        ants_img,
        overlay=mask,
        overlay_alpha=0.4,
        axis=2,
        nslices=9,
        ncol=3,
        figsize=2,
        title=title,
    )
