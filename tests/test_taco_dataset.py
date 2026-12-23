"""Tests for the TACO dataset access layer (Task 1.3).

Uses a small synthetic TACO dataset built with ``taco.open_writer`` —
no CloudSEN12+ data is downloaded. These tests verify reader integration
and metadata/split access only; they do NOT validate the real dataset.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from taco.extensions.sample.split import Split

import taco

from src.data.taco_dataset import DatasetAccessError, TacoCloudDataset


def _encode(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _make_synthetic_taco(path: Path) -> Path:
    contract = taco.Contract(
        structure=["image.npy", "mask.npy"],
        metadata=[taco.Level("samples", split=Split)],
    )
    collection = taco.Collection(
        contract=contract,
        id="orbitra-synthetic-test",
        description="Synthetic TACO fixture for ORBITRA tests",
        licenses=["MIT"],
        providers=["orbitra-tests"],
        tasks=["segmentation"],
    )
    target = path / "synthetic.taco.zip"
    with taco.open_writer(collection, target, overwrite=True) as writer:
        for index, split in enumerate(["train", "train", "test"]):
            image = np.zeros((13, 8, 8), dtype=np.float32)
            writer.add(
                taco.Sample(
                    id=f"sample-{index}",
                    metadata=taco.Metadata(split=Split(split=split)),
                    assets=[
                        taco.Asset(_encode(image), path="image.npy"),
                        taco.Asset(_encode(np.zeros((8, 8), dtype=np.uint8)), path="mask.npy"),
                    ],
                )
            )
        writer.run()
    return target


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory) -> Path:
    return _make_synthetic_taco(tmp_path_factory.mktemp("taco"))


def test_open_dataset(synthetic_dataset):
    ds = TacoCloudDataset(synthetic_dataset)
    assert ds.sources
    assert set(ds.structure) == {"image.npy", "mask.npy"}


def test_metadata_and_splits(synthetic_dataset):
    ds = TacoCloudDataset(synthetic_dataset)
    table = ds.metadata()
    assert table.num_rows == 3
    assert ds.splits() == {"train": 2, "test": 1}


def test_missing_source_raises(tmp_path):
    with pytest.raises(DatasetAccessError, match="not found"):
        TacoCloudDataset(tmp_path / "does-not-exist")


def test_invalid_source_raises(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a taco dataset")
    with pytest.raises(DatasetAccessError):
        TacoCloudDataset(bad)
