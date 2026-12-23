"""Task 2.2 tests — dataset loader, crops, augmentation, metrics, training.

No pretrained-weight downloads, no full-dataset downloads. Real-catalog
tests read only the ~1 MB .tacocat parquet files already cached locally.
Synthetic rasters are injected through the dataset's ``fetch`` hook, so
no TACO payload I/O happens in unit tests.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.augment import identity_aug, random_geometric_aug
from src.data.cloudsen12_dataset import (
    CloudSEN12Dataset,
    load_catalog_entries,
)
from src.evaluation.metrics import (
    confusion_matrix,
    segmentation_metrics,
    soft_dice_loss,
)
from src.training.train import (
    _smoke_datasets,
    load_checkpoint,
    save_checkpoint,
    segmentation_loss,
)

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data/raw/cloudsen12plus-l1c-high/.tacocat"


# ---------------------------------------------------------------- helpers

def _entry(split="train", sample_id="S", hw=(64, 64)):
    """Synthetic catalog entry; input offset 0, target offset 1 so the
    injected ``fetch`` can tell them apart by location string."""
    return {
        "split": split, "sample_id": sample_id, "shape_hw": hw,
        "input": {"source_file": "p.zip", "offset": 0, "size": 10},
        "target": {"source_file": "p.zip", "offset": 1, "size": 10},
    }


def _fetch(s2_arr, lbl_arr):
    """fetch callable: '/vsisubfile/1_' marks the target payload."""
    def fetch(location: str):
        return lbl_arr if "/vsisubfile/1_" in location else s2_arr
    return fetch


def _const_s2(h=64, w=64, value=1000, pad_right=0, pad_bottom=0, bands=13):
    """Synthetic (bands,H,W) uint16 image; optional zero padding edges."""
    arr = np.full((bands, h, w), value, dtype=np.uint16)
    if pad_right:
        arr[:, :, w - pad_right:] = 0
    if pad_bottom:
        arr[:, h - pad_bottom:, :] = 0
    return arr


def _const_label(h=64, w=64, cls=1):
    return np.full((1, h, w), cls, dtype=np.uint8)


def _ds(entries, fetch, **kw):
    kw.setdefault("crop_size", 64)
    return CloudSEN12Dataset(
        "train", entries=entries, fetch=fetch,
        train_crops=kw.pop("train_crops", True), **kw,
    )


# ---------------------------------------------------------------- catalog

class TestCatalog:
    @pytest.mark.skipif(not (CACHE / "sample.parquet").exists(),
                        reason="catalog not cached")
    def test_split_counts_preserved(self):
        entries = load_catalog_entries(CACHE)
        counts = {}
        for e in entries:
            counts[e["split"]] = counts.get(e["split"], 0) + 1
        assert counts == {"train": 9175, "validation": 612, "test": 1060}

    @pytest.mark.skipif(not (CACHE / "sample.parquet").exists(),
                        reason="catalog not cached")
    def test_dataset_len_and_split_isolation(self):
        tr = CloudSEN12Dataset("train", cache_dir=CACHE)
        va = CloudSEN12Dataset("validation", cache_dir=CACHE)
        te = CloudSEN12Dataset("test", cache_dir=CACHE)
        assert (len(tr), len(va), len(te)) == (9175, 612, 1060)
        assert all(e["split"] == s for s, ds in
                   (("train", tr), ("validation", va), ("test", te))
                   for e in ds.entries)


# ---------------------------------------------------------------- dataset

class TestDataset:
    def test_shapes_and_dtypes(self):
        ds = _ds([_entry()], _fetch(_const_s2(), _const_label()))
        img, lbl = ds[0]
        assert img.shape == (4, 64, 64) and img.dtype == torch.float32
        assert lbl.shape == (64, 64) and lbl.dtype == torch.int64

    def test_normalization_applied(self):
        mean = np.full(4, 0.1, dtype=np.float32)
        std = np.full(4, 0.5, dtype=np.float32)
        ds = _ds([_entry()], _fetch(_const_s2(), _const_label()),
                 mean=mean, std=std)
        img, _ = ds[0]
        # DN 1000 -> reflectance 0.1 -> (0.1 - 0.1) / 0.5 = 0
        assert torch.allclose(img, torch.zeros_like(img), atol=1e-6)

    def test_padding_excluded_from_labels(self):
        s2 = _const_s2(pad_right=8, pad_bottom=8)
        ds = _ds([_entry()], _fetch(s2, _const_label()), crop_size=64)
        _, lbl = ds[0]
        assert (lbl[56:, :] == 255).all()
        assert (lbl[:, 56:] == 255).all()
        assert (lbl[:56, :56] == 1).all()

    def test_train_crop_stays_in_valid_region(self):
        s2 = _const_s2(pad_right=8, pad_bottom=8)
        ds = _ds([_entry()], _fetch(s2, _const_label()),
                 crop_size=32, train_crops=True)
        img, m = ds[0]
        assert img.shape == (4, 32, 32) and m.shape == (32, 32)
        # crop lies inside the valid 56x56 region -> no padding, no 255s
        assert float(img.min()) > 0
        assert not (m == 255).any()

    def test_eval_crop_deterministic(self):
        s2 = _const_s2(pad_right=8, pad_bottom=8)
        ds = _ds([_entry()], _fetch(s2, _const_label()),
                 crop_size=32, train_crops=False)
        assert torch.equal(ds[0][0], ds[0][0])
        assert torch.equal(ds[0][1], ds[0][1])

    def test_same_idx_reproducible(self):
        ds = _ds([_entry()], _fetch(_const_s2(), _const_label()),
                 crop_size=32, train_crops=True)
        assert torch.equal(ds[0][0], ds[0][0])

    def test_large_sample_crop(self):
        s2 = _const_s2(h=96, w=96, pad_right=16, pad_bottom=16)
        ds = _ds([_entry(hw=(96, 96))],
                 _fetch(s2, _const_label(96, 96)),
                 crop_size=64, train_crops=True)
        img, m = ds[0]
        assert img.shape == (4, 64, 64) and m.shape == (64, 64)
        assert float(img.min()) > 0 and not (m == 255).any()


# ---------------------------------------------------------------- augment

class TestAugment:
    def test_identity(self):
        img = np.random.rand(4, 16, 16).astype(np.float32)
        m = np.random.randint(0, 4, (16, 16)).astype(np.uint8)
        m[0, 0] = 255
        oi, om = identity_aug(img, m)
        assert np.array_equal(oi, img) and np.array_equal(om, m)

    def test_alignment_via_broadcast_mask(self):
        m = np.random.randint(0, 5, (16, 16)).astype(np.uint8)
        m[m == 4] = 255
        img = np.broadcast_to(m.astype(np.float32), (4, 16, 16)).copy()
        rng = np.random.default_rng(0)
        for _ in range(10):
            oi, om = random_geometric_aug(img, m, rng, 0.5, 0.5)
            for c in range(4):
                assert np.array_equal(oi[c], om.astype(np.float32))
            assert set(np.unique(om)) <= {0, 1, 2, 3, 255}

    def test_deterministic_with_seed(self):
        img = np.random.rand(4, 16, 16).astype(np.float32)
        m = np.random.randint(0, 4, (16, 16)).astype(np.uint8)
        a = random_geometric_aug(img, m, np.random.default_rng(123), 1.0, 1.0)
        b = random_geometric_aug(img, m, np.random.default_rng(123), 1.0, 1.0)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])

    def test_disabled_is_identity(self):
        img = np.random.rand(4, 16, 16).astype(np.float32)
        m = np.random.randint(0, 4, (16, 16)).astype(np.uint8)
        oi, om = random_geometric_aug(img, m, np.random.default_rng(0), 0.0, 0.0)
        assert np.array_equal(oi, img) and np.array_equal(om, m)

    def test_shape_mismatch_rejected(self):
        with pytest.raises(ValueError):
            random_geometric_aug(np.zeros((4, 8, 8)), np.zeros((4, 8)),
                                 np.random.default_rng(0))


# ---------------------------------------------------------------- metrics

class TestMetrics:
    @staticmethod
    def _onehot_logits(labels, h, w, num_classes=4, ignore_val=-10.0, hit=10.0):
        logits = np.full((1, num_classes, h, w), ignore_val, dtype=np.float32)
        for i in range(h):
            for j in range(w):
                c = int(labels[0, i, j])
                if 0 <= c < num_classes:
                    logits[0, c, i, j] = hit
        return logits

    def test_perfect_predictions(self):
        labels = np.array([[[0, 1], [2, 3]]], dtype=np.int64)
        m = segmentation_metrics(self._onehot_logits(labels, 2, 2), labels)
        assert m["miou"] == pytest.approx(1.0)
        assert m["pixel_accuracy"] == pytest.approx(1.0)

    def test_ignore_index_excluded(self):
        labels = np.array([[[0, 255], [2, 3]]], dtype=np.int64)
        logits = self._onehot_logits(labels, 2, 2)
        logits[0, 1, 0, 1] = 10  # confidently wrong at the ignored pixel
        m = segmentation_metrics(logits, labels)
        assert m["n_valid_pixels"] == 3
        assert m["confusion_matrix"].sum() == 3
        assert np.isnan(m["iou"][1])          # class 1 absent -> NaN, excluded
        assert m["miou"] == pytest.approx(1.0)

    def test_known_iou(self):
        labels = np.array([[[0, 0], [1, 1]]], dtype=np.int64)
        logits = np.full((1, 4, 2, 2), -10.0, dtype=np.float32)
        logits[0, 0] = 10  # predict all class 0
        m = segmentation_metrics(logits, labels)
        # class0: tp=2 fp=2 fn=0 -> iou 0.5 ; class1: tp=0 fp=0 fn=2 -> iou 0
        assert m["iou"][0] == pytest.approx(0.5)
        assert m["iou"][1] == pytest.approx(0.0)
        assert m["miou"] == pytest.approx(0.25)  # absent classes excluded

    def test_confusion_matrix_shape(self):
        cm = confusion_matrix(
            np.zeros((1, 4, 4, 4)),
            np.random.randint(0, 4, (1, 4, 4)))
        assert cm.shape == (4, 4)

    def test_soft_dice_ignore(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 4, 8, 8)
        labels = torch.randint(0, 4, (2, 8, 8))
        labels[:, :2, :2] = 255
        logits2 = logits.clone()
        logits2[:, :, :2, :2] = torch.randn(2, 4, 2, 2)  # scramble ignored px
        assert torch.allclose(soft_dice_loss(logits, labels),
                              soft_dice_loss(logits2, labels))


# ---------------------------------------------------------------- training

class TestTraining:
    def test_loss_ignores_255(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 8, 8)
        labels = torch.randint(0, 4, (1, 8, 8))
        labels[:, :2, :2] = 255
        logits2 = logits.clone()
        logits2[:, :, :2, :2] = torch.randn(1, 4, 2, 2)  # ignored px: any logits OK
        assert torch.allclose(segmentation_loss(logits, labels),
                              segmentation_loss(logits2, labels))
        # sanity: changing VALID pixels must change the loss
        labels_c = labels.clone()
        labels_c[:, 2:, 2:] = torch.randint(0, 4, (1, 6, 6))
        assert not torch.allclose(segmentation_loss(logits, labels),
                                  segmentation_loss(logits, labels_c))

    def test_checkpoint_roundtrip(self, tmp_path):
        from src.models.tiny_unet import TinyUNet
        model = TinyUNet()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        p = tmp_path / "ckpt.pt"
        save_checkpoint(p, model, opt, epoch=3, best_miou=0.5, cfg={"a": 1})
        model2 = TinyUNet()
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
        ck = load_checkpoint(p, model2, opt2)
        assert ck["epoch"] == 3 and ck["best_miou"] == 0.5
        for a, b in zip(model.parameters(), model2.parameters()):
            assert torch.equal(a, b)

    def test_smoke_datasets_shapes(self):
        cfg = yaml.safe_load((REPO / "configs/train.yaml").read_text())
        cfg["seed"] = 0
        tr, va, _ = _smoke_datasets(cfg)
        x, y = tr[0]
        assert x.shape == (4, 64, 64) and y.shape == (64, 64)

    def test_training_smoke_subprocess(self):
        """Full --smoke run: 1 epoch, CPU, no downloads, no TACO I/O."""
        proc = subprocess.run(
            [sys.executable, "-m", "src.training.train",
             "--config", "configs/train.yaml", "--smoke",
             "--output-dir", "data/processed/smoke_ckpt"],
            cwd=REPO, capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stderr[-3000:]
        assert "done. best_mIoU" in proc.stdout
        assert (REPO / "data/processed/smoke_ckpt/last.pt").exists()
