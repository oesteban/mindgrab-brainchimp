"""
Ref
    - https://docs.pytest.org/en/stable/how-to/tmp_path.html
    - https://docs.pytest.org/en/stable/how-to/monkeypatch.html
"""

import importlib
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import polars as pl
import torch
from nibabel.orientations import aff2axcodes

from brainchimp.dataset import MacaqueDataset

prepare_module = importlib.import_module("brainchimp.prepare")


TEST_SUB_DIR = Path(__file__).parent / "test_sub"


def _prepare_test_env(tmp_path, monkeypatch):
    # raw dataset
    rows = [
        {
            "subject_id": "sub1",
            "site": "test",
            "img_path": str(TEST_SUB_DIR / "sub1_T1w.nii.gz"),
            "mask_path": str(TEST_SUB_DIR / "sub1_mask.nii.gz"),
        },
        {
            "subject_id": "sub2",
            "site": "test",
            "img_path": str(TEST_SUB_DIR / "sub2_T1w.nii.gz"),
            "mask_path": str(TEST_SUB_DIR / "sub2_mask.nii.gz"),
        },
    ]
    pl.DataFrame(rows).write_parquet(tmp_path / "complete_dataset.parquet")

    # attributes
    monkeypatch.setattr(prepare_module, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_module, "DATASET", tmp_path / "complete_dataset.parquet")

    # conformed dataset
    prepare_module.prepare(scale=2.0)


def test_prepare(tmp_path, monkeypatch):
    # prepare test env
    monkeypatch.chdir(tmp_path)
    _prepare_test_env(tmp_path, monkeypatch)
    table = pl.read_parquet(tmp_path / "data" / "train.parquet")

    # check conformed dataset
    for row in table.iter_rows(named=True):
        # load img and mask
        img = nib.load(row["cache_img_path"])
        img_data = np.asarray(img.dataobj)  # type: ignore
        mask = nib.load(row["cache_mask_path"])
        mask_data = np.asarray(mask.dataobj)  # type: ignore

        # check img
        assert img_data.dtype == np.uint8
        assert img.shape == (256, 256, 256)  # type: ignore
        assert np.allclose(img.header.get_zooms()[:3], (1, 1, 1))  # type: ignore
        assert aff2axcodes(img.affine) == ("L", "I", "A")  # type: ignore
        assert 0 <= img_data.min() <= img_data.max() <= 255

        # check mask
        assert mask_data.dtype == np.uint8
        assert mask.shape == (256, 256, 256)  # type: ignore
        assert set(np.unique(mask_data)).issubset({0, 1})
        assert mask_data.any()


def test_dataset(tmp_path, monkeypatch):
    # prepare test env
    monkeypatch.chdir(tmp_path)
    _prepare_test_env(tmp_path, monkeypatch)
    table = pl.read_parquet(tmp_path / "data" / "train.parquet")

    # create dataset
    dataset = MacaqueDataset(table, crop=128)

    # check load time under 1s
    start = time.perf_counter()
    img, mask = dataset[0]
    load_time = time.perf_counter() - start
    assert load_time < 1.0

    # check crop img
    assert img.dtype == torch.float32
    assert img.shape == (1, 128, 128, 128)
    assert 0 <= img.min() <= img.max() <= 1

    # check crop mask
    assert mask.dtype == torch.int64
    assert mask.shape == (128, 128, 128)
    assert mask.any()
