"""Task 2.2 tests — dataset loader, crops, augmentation, metrics, training.

No pretrained-weight downloads, no full-dataset downloads. Real-catalog
tests read only the ~1 MB .tacocat parquet files already cached locally.
Synthetic rasters are injected through the dataset's ``fetch`` hook, so
no TACO payload I/O happens in unit tests.
"""

from __future__ import annotations

import random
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
    REQUIRED_CKPT_KEYS,
    _smoke_datasets,
    build_optimizer_and_scheduler,
    evaluate,
    load_checkpoint,
    save_checkpoint,
    segmentation_loss,
    update_best_and_save_checkpoints,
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

    def _tiny_cfg(self, scheduler="cosine", epochs=4, batch_size=2):
        return {
            "seed": 42,
            "model": {"pretrained": False, "num_classes": 4},
            "data": {"crop_size": 64, "normalization_json": "configs/normalization.json"},
            "train": {
                "epochs": epochs, "batch_size": batch_size, "scheduler": scheduler,
                "dice_weight": 1.0, "ignore_index": 255, "early_stopping_patience": 5,
            },
            "optimizer": {"encoder_lr": 1e-4, "decoder_lr": 1e-3, "weight_decay": 1e-4},
        }

    def test_checkpoint_roundtrip(self, tmp_path):
        from src.models.tiny_unet import TinyUNet
        cfg = self._tiny_cfg()
        model = TinyUNet()
        opt, sched, _ = build_optimizer_and_scheduler(model, cfg)
        # Perform one dummy step so optimizer state is populated
        x = torch.randn(2, 4, 32, 32)
        y = torch.randint(0, 4, (2, 32, 32))
        segmentation_loss(model(x), y).backward()
        opt.step()
        sched.step()
        gen = torch.Generator().manual_seed(99)
        _ = torch.rand(5, generator=gen)

        norm_meta = {"mean": [0.2] * 4, "std": [0.1] * 4, "sha256": "abc123"}
        p = tmp_path / "ckpt.pt"
        save_checkpoint(
            p, model, opt, epoch=3, best_miou=0.5, cfg=cfg,
            scheduler=sched, bad_epochs=2, dataloader_gen=gen,
            normalization=norm_meta,
            model_meta={"architecture": "TinyUNet", "num_classes": 4},
            dataset_meta={"dataset": "synthetic", "test_split_used": False},
        )
        expected_py = random.random()
        expected_np = np.random.rand(3)
        expected_th = torch.rand(3)
        expected_dl = torch.rand(3, generator=gen)

        model2 = TinyUNet()
        opt2, sched2, _ = build_optimizer_and_scheduler(model2, cfg)
        gen2 = torch.Generator().manual_seed(0)
        ck = load_checkpoint(
            p, model2, opt2, scheduler=sched2, dataloader_gen=gen2,
            cfg=cfg, normalization=norm_meta, restore_rng=True,
        )
        for key in REQUIRED_CKPT_KEYS:
            assert key in ck, f"missing key {key}"
        assert ck["epoch"] == 3 and ck["best_miou"] == 0.5 and ck["bad_epochs"] == 2
        for a, b in zip(model.parameters(), model2.parameters()):
            assert torch.equal(a, b)
        assert opt2.state_dict()["param_groups"] == opt.state_dict()["param_groups"]
        assert sched2.state_dict() == sched.state_dict()
        # RNG restoration produces identical next draws
        assert random.random() == expected_py
        assert np.array_equal(np.random.rand(3), expected_np)
        assert torch.equal(torch.rand(3), expected_th)
        assert torch.equal(torch.rand(3, generator=gen2), expected_dl)

    def test_checkpoint_plateau_scheduler_restored(self, tmp_path):
        from src.models.tiny_unet import TinyUNet
        cfg = self._tiny_cfg(scheduler="plateau", epochs=6)
        model = TinyUNet()
        opt, sched, _ = build_optimizer_and_scheduler(model, cfg)
        for _ in range(4):
            sched.step(0.1)  # triggers LR decay
        decayed_lr = opt.param_groups[0]["lr"]
        p = tmp_path / "plateau.pt"
        save_checkpoint(p, model, opt, epoch=4, best_miou=0.1, cfg=cfg,
                        scheduler=sched, bad_epochs=3)

        model2 = TinyUNet()
        opt2, sched2, _ = build_optimizer_and_scheduler(model2, cfg)
        ck = load_checkpoint(p, model2, opt2, scheduler=sched2, cfg=cfg)
        assert ck["bad_epochs"] == 3
        assert opt2.param_groups[0]["lr"] == pytest.approx(decayed_lr)
        assert sched2.state_dict() == sched.state_dict()

    def test_checkpoint_config_mismatch_rejected(self, tmp_path):
        from src.models.tiny_unet import TinyUNet
        cfg = self._tiny_cfg(scheduler="cosine", epochs=4, batch_size=2)
        model = TinyUNet()
        opt, sched, _ = build_optimizer_and_scheduler(model, cfg)
        norm_meta = {"mean": [0.2] * 4, "std": [0.1] * 4, "sha256": "abc"}
        p = tmp_path / "cfg.pt"
        save_checkpoint(p, model, opt, epoch=0, best_miou=0.2, cfg=cfg,
                        scheduler=sched, normalization=norm_meta)

        bad_cfg = self._tiny_cfg(scheduler="plateau", epochs=4, batch_size=8)
        m2 = TinyUNet()
        o2, s2, _ = build_optimizer_and_scheduler(m2, bad_cfg)
        with pytest.raises(ValueError, match="incompatible checkpoint configuration"):
            load_checkpoint(p, m2, o2, scheduler=s2, cfg=bad_cfg, normalization=norm_meta)

        bad_norm = {"mean": [0.9] * 4, "std": [0.1] * 4, "sha256": "xyz"}
        m3 = TinyUNet()
        o3, s3, _ = build_optimizer_and_scheduler(m3, cfg)
        with pytest.raises(ValueError, match="normalization"):
            load_checkpoint(p, m3, o3, scheduler=s3, cfg=cfg, normalization=bad_norm)

    def test_checkpoint_atomic_save_preserves_previous(self, tmp_path, monkeypatch):
        from src.models.tiny_unet import TinyUNet
        cfg = self._tiny_cfg()
        model = TinyUNet()
        opt, sched, _ = build_optimizer_and_scheduler(model, cfg)
        p = tmp_path / "last.pt"
        save_checkpoint(p, model, opt, epoch=1, best_miou=0.3, cfg=cfg, scheduler=sched)
        orig_bytes = p.read_bytes()

        def _boom(*args, **kwargs):
            raise RuntimeError("simulated disk failure")

        monkeypatch.setattr(torch, "save", _boom)
        with pytest.raises(RuntimeError, match="simulated disk failure"):
            save_checkpoint(p, model, opt, epoch=2, best_miou=0.9, cfg=cfg, scheduler=sched)

        # Previous valid checkpoint is untouched and no temp file left behind
        assert p.read_bytes() == orig_bytes
        assert not p.with_name(f".{p.name}.tmp").exists()

    def test_best_and_last_checkpoint_update_logic(self, tmp_path):
        """Improved mIoU updates best.pt; lower mIoU preserves best.pt."""
        from src.models.tiny_unet import TinyUNet

        cfg = self._tiny_cfg()
        model = TinyUNet()
        opt, sched, _ = build_optimizer_and_scheduler(model, cfg)
        gen = torch.Generator().manual_seed(11)
        norm_meta = {"mean": [0.2] * 4, "std": [0.1] * 4, "sha256": "abc"}
        model_meta = {"architecture": "TinyUNet", "num_classes": 4}
        dataset_meta = {"dataset": "synthetic", "test_split_used": False}
        common = dict(
            scheduler=sched,
            dataloader_gen=gen,
            normalization=norm_meta,
            model_meta=model_meta,
            dataset_meta=dataset_meta,
        )
        best_path = tmp_path / "best.pt"
        last_path = tmp_path / "last.pt"

        # Epoch 0: improves over -1.0 -> updates both best.pt and last.pt
        best_miou, bad_epochs, is_best = update_best_and_save_checkpoints(
            best_path, last_path, model, opt, epoch=0, current_miou=0.40,
            best_miou=-1.0, bad_epochs=0, cfg=cfg, **common,
        )
        assert is_best is True
        assert best_miou == pytest.approx(0.40) and bad_epochs == 0
        best_bytes_ep0 = best_path.read_bytes()
        for p in (best_path, last_path):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            assert all(k in ck for k in REQUIRED_CKPT_KEYS)
            assert ck["epoch"] == 0 and ck["best_miou"] == pytest.approx(0.40)
            assert ck["bad_epochs"] == 0

        # Epoch 1: lower mIoU -> best.pt untouched, last.pt updated, bad_epochs incremented
        best_miou, bad_epochs, is_best = update_best_and_save_checkpoints(
            best_path, last_path, model, opt, epoch=1, current_miou=0.25,
            best_miou=best_miou, bad_epochs=bad_epochs, cfg=cfg, **common,
        )
        assert is_best is False
        assert best_miou == pytest.approx(0.40) and bad_epochs == 1
        assert best_path.read_bytes() == best_bytes_ep0
        ck_last = torch.load(last_path, map_location="cpu", weights_only=False)
        assert ck_last["epoch"] == 1
        assert ck_last["best_miou"] == pytest.approx(0.40)
        assert ck_last["bad_epochs"] == 1

        # Epoch 2: higher mIoU -> both updated, bad_epochs reset to 0
        best_miou, bad_epochs, is_best = update_best_and_save_checkpoints(
            best_path, last_path, model, opt, epoch=2, current_miou=0.60,
            best_miou=best_miou, bad_epochs=bad_epochs, cfg=cfg, **common,
        )
        assert is_best is True
        assert best_miou == pytest.approx(0.60) and bad_epochs == 0
        for p in (best_path, last_path):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            assert all(k in ck for k in REQUIRED_CKPT_KEYS)
            assert ck["epoch"] == 2 and ck["best_miou"] == pytest.approx(0.60)
            assert ck["bad_epochs"] == 0

    def test_train_save_resume_next_epoch_integration(self, tmp_path):
        """Train epoch 0, save, reconstruct objects, resume, finish epoch 1."""
        from torch.utils.data import DataLoader
        from src.models.tiny_unet import TinyUNet

        cfg = self._tiny_cfg(scheduler="cosine", epochs=3, batch_size=2)
        cfg["seed"] = 7
        train_ds, val_ds, norm_meta = _smoke_datasets(cfg)
        last_path = tmp_path / "last.pt"
        best_path = tmp_path / "best.pt"

        # --- Epoch 0 ---
        gen1 = torch.Generator().manual_seed(7)
        tr_loader1 = DataLoader(train_ds, batch_size=2, shuffle=True, generator=gen1)
        va_loader1 = DataLoader(val_ds, batch_size=2, shuffle=False)
        m1 = TinyUNet()
        opt1, sched1, _ = build_optimizer_and_scheduler(m1, cfg)
        m1.train()
        for x, y in tr_loader1:
            loss = segmentation_loss(m1(x), y)
            opt1.zero_grad(set_to_none=True)
            loss.backward()
            opt1.step()
        val0 = evaluate(m1, va_loader1, "cpu")
        sched1.step()
        lr_after_ep0 = opt1.param_groups[0]["lr"]
        save_checkpoint(best_path, m1, opt1, epoch=0, best_miou=val0["miou"], cfg=cfg,
                        scheduler=sched1, bad_epochs=0, dataloader_gen=gen1,
                        normalization=norm_meta)
        save_checkpoint(last_path, m1, opt1, epoch=0, best_miou=val0["miou"], cfg=cfg,
                        scheduler=sched1, bad_epochs=0, dataloader_gen=gen1,
                        normalization=norm_meta)

        # --- Reconstruct & Resume at Epoch 1 ---
        gen2 = torch.Generator().manual_seed(0)
        m2 = TinyUNet()
        opt2, sched2, _ = build_optimizer_and_scheduler(m2, cfg)
        ck = load_checkpoint(
            last_path, m2, opt2, scheduler=sched2, dataloader_gen=gen2,
            device="cpu", cfg=cfg, normalization=norm_meta, restore_rng=True,
        )
        start_epoch = ck["epoch"] + 1
        assert start_epoch == 1
        assert opt2.param_groups[0]["lr"] == pytest.approx(lr_after_ep0)

        tr_loader2 = DataLoader(train_ds, batch_size=2, shuffle=True, generator=gen2)
        m2.train()
        for x, y in tr_loader2:
            loss = segmentation_loss(m2(x), y)
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            opt2.step()
        val1 = evaluate(m2, va_loader1, "cpu")
        sched2.step()
        # Cosine scheduler progressed strictly from epoch 0 LR to epoch 1 LR
        assert opt2.param_groups[0]["lr"] < lr_after_ep0

        best_miou = ck["best_miou"]
        bad_epochs = ck["bad_epochs"]
        if val1["miou"] > best_miou:
            best_miou = val1["miou"]
            bad_epochs = 0
            save_checkpoint(best_path, m2, opt2, epoch=start_epoch, best_miou=best_miou,
                            cfg=cfg, scheduler=sched2, bad_epochs=bad_epochs,
                            dataloader_gen=gen2, normalization=norm_meta)
        else:
            bad_epochs += 1
        save_checkpoint(last_path, m2, opt2, epoch=start_epoch, best_miou=best_miou,
                        cfg=cfg, scheduler=sched2, bad_epochs=bad_epochs,
                        dataloader_gen=gen2, normalization=norm_meta)

        reloaded_last = torch.load(last_path, map_location="cpu", weights_only=False)
        reloaded_best = torch.load(best_path, map_location="cpu", weights_only=False)
        assert reloaded_last["epoch"] == 1
        assert reloaded_last["bad_epochs"] == (0 if val1["miou"] > val0["miou"] else 1)
        if val1["miou"] > val0["miou"]:
            assert reloaded_best["epoch"] == 1
        else:
            assert reloaded_best["epoch"] == 0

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
