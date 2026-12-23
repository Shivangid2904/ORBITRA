"""ORBITRA Task 2.2 — FP32 training loop for U-Net + MobileNetV3.

Usage (repo root, inside .venv):

    python -m src.training.train --config configs/train.yaml
    python -m src.training.train --config configs/train.yaml --smoke   # CPU plumbing check
    python -m src.training.train --config configs/train.yaml --resume checkpoints/last.pt

Design notes:
- FP32 only (mixed precision / INT8 are later tasks).
- Loss = CE(ignore_index=255) + soft-Dice (see src/evaluation/metrics.py).
- Discriminative LRs: encoder 1e-4, decoder 1e-3 (configurable).
- Best checkpoint selected by validation mIoU; early stopping patience on
  val mIoU; last checkpoint written every epoch for resume.
- Test split is never touched.
- MLflow logging is optional (guarded import); local ``mlruns/`` by
  default, git-ignored.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.augment import random_geometric_aug
from src.data.cloudsen12_dataset import CloudSEN12Dataset
from src.evaluation.metrics import segmentation_metrics, soft_dice_loss
from src.models.unet_mobilenetv3 import UNetMobileNetV3

REPO_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_normalization(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(Path(path).read_text())
    mean = np.asarray(data["mean"], dtype=np.float32)
    std = np.asarray(data["std"], dtype=np.float32)
    assert mean.shape == (4,) and std.shape == (4,)
    return mean, std


def build_datasets(cfg: dict, device_agnostic: bool = True):
    """Return (train_ds, val_ds). Test split intentionally absent."""
    data_cfg = cfg["data"]
    cache = Path(data_cfg.get("cache_dir", "data/raw/cloudsen12plus-l1c-high/.tacocat"))
    mean, std = load_normalization(REPO_ROOT / data_cfg["normalization_json"])

    aug_cfg = data_cfg.get("augmentation", {})
    use_aug = aug_cfg.get("enabled", True)

    def make_augment(rng_seed_offset: int = 0):
        if not use_aug:
            return None
        fp = float(aug_cfg.get("flip_prob", 0.5))
        rp = float(aug_cfg.get("rot90_prob", 0.5))
        return lambda img, m, rng: random_geometric_aug(img, m, rng, fp, rp)

    train_ds = CloudSEN12Dataset(
        "train", cache_dir=cache,
        source=data_cfg.get("source", "hf"),
        snapshot_root=data_cfg.get("snapshot_root"),
        mean=mean, std=std,
        crop_size=int(data_cfg.get("crop_size", 512)),
        train_crops=True,
        augment=make_augment(),
        seed=int(cfg["seed"]),
    )
    val_ds = CloudSEN12Dataset(
        "validation", cache_dir=cache,
        source=data_cfg.get("source", "hf"),
        snapshot_root=data_cfg.get("snapshot_root"),
        mean=mean, std=std,
        crop_size=int(data_cfg.get("crop_size", 512)),
        train_crops=False,
        augment=None,
        seed=int(cfg["seed"]),
    )
    return train_ds, val_ds, {"mean": mean.tolist(), "std": std.tolist()}


def segmentation_loss(logits: torch.Tensor, labels: torch.Tensor,
                      num_classes: int = 4, dice_weight: float = 1.0,
                      ignore: int = 255) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, ignore_index=ignore)
    dice = soft_dice_loss(logits, labels, num_classes=num_classes, ignore=ignore)
    return ce + dice_weight * dice


def evaluate(model, loader, device, num_classes=4):
    model.eval()
    tot_loss, n = 0.0, 0
    cms = []
    with torch.no_grad():
        for img, lbl in loader:
            img, lbl = img.to(device), lbl.to(device)
            logits = model(img)
            tot_loss += float(segmentation_loss(logits, lbl).item()) * img.shape[0]
            n += img.shape[0]
            m = segmentation_metrics(
                logits.cpu().numpy(), lbl.cpu().numpy(),
                num_classes=num_classes,
            )
            cms.append(m["confusion_matrix"])
    # aggregate confusion matrix then derive metrics for exactness
    cm = np.sum(cms, axis=0)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan)
    present = union > 0
    miou = float(np.nanmean(iou[present])) if present.any() else float("nan")
    return {
        "loss": tot_loss / max(n, 1),
        "miou": miou,
        "iou": iou.tolist(), "precision": prec.tolist(), "recall": rec.tolist(),
        "confusion_matrix": cm.tolist(),
        "pixel_accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan"),
    }


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_miou: float,
                    cfg: dict, extra: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_miou": best_miou,
        "config": cfg,
        "extra": extra or {},
    }, path)


def load_checkpoint(path: Path, model, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    ap.add_argument("--smoke", action="store_true",
                    help="tiny synthetic run for CPU plumbing verification")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.smoke:
        cfg = dict(cfg)
        cfg["smoke"] = True
        cfg.setdefault("train", {})["epochs"] = 1
        cfg["train"]["max_steps"] = 2

    set_seed(int(cfg["seed"]))
    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"device={device} seed={cfg['seed']}")

    # ---- data ---------------------------------------------------------
    if cfg.get("smoke"):
        train_ds, val_ds, norm_info = _smoke_datasets(cfg)
    else:
        train_ds, val_ds, norm_info = build_datasets(cfg)
    print(f"train samples: {len(train_ds)}  val samples: {len(val_ds)}")

    tcfg = cfg["train"]
    bs = int(tcfg.get("batch_size", 4))
    nw = int(tcfg.get("num_workers", 0 if cfg.get("smoke") else 2))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=nw, drop_last=True,
                              persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=nw, persistent_workers=nw > 0)

    # ---- model ---------------------------------------------------------
    mcfg = cfg["model"]
    model = UNetMobileNetV3(
        pretrained=bool(mcfg.get("pretrained", True)) and not cfg.get("smoke"),
        num_classes=int(mcfg.get("num_classes", 4)),
    ).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # discriminative LR: encoder vs decoder/head
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt_cfg = cfg["optimizer"]
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": float(opt_cfg.get("encoder_lr", 1e-4))},
        {"params": dec_params, "lr": float(opt_cfg.get("decoder_lr", 1e-3))},
    ], weight_decay=float(opt_cfg.get("weight_decay", 1e-4)))

    epochs = int(tcfg.get("epochs", 25))
    patience = int(tcfg.get("early_stopping_patience", 5))
    sched_name = str(tcfg.get("scheduler", "cosine")).lower()
    scheduler = None
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs)
    elif sched_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3)
    elif sched_name != "none":
        raise ValueError(f"unknown scheduler {sched_name!r}")

    dice_w = float(tcfg.get("dice_weight", 1.0))
    ignore = int(tcfg.get("ignore_index", 255))

    start_epoch, best_miou = 0, -1.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, device)
        start_epoch, best_miou = ckpt["epoch"] + 1, ckpt.get("best_miou", -1.0)
        print(f"resumed from {args.resume} at epoch {start_epoch} (best_miou={best_miou:.4f})")

    # ---- MLflow (optional) ---------------------------------------------
    mlflow = None
    run = None
    try:
        import os
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow
        mlflow.set_tracking_uri(str(REPO_ROOT / cfg.get("mlflow", {}).get("tracking_uri", "mlruns")))
        mlflow.set_experiment(cfg.get("mlflow", {}).get("experiment", "orbitra-seg-fp32"))
        run = mlflow.start_run(run_name=cfg.get("mlflow", {}).get("run_name"))
        mlflow.log_params({
            "seed": cfg["seed"], "batch_size": bs, "epochs": epochs,
            "encoder_lr": opt_cfg.get("encoder_lr"),
            "decoder_lr": opt_cfg.get("decoder_lr"),
            "scheduler": sched_name, "dice_weight": dice_w,
            "pretrained": mcfg.get("pretrained", True),
            "crop_size": cfg["data"].get("crop_size", 512),
            "smoke": bool(cfg.get("smoke")),
        })
        mlflow.log_dict(norm_info, "normalization.json")
        mlflow.log_dict(cfg, "train_config.yaml")
        mlflow.log_params({
            "torch": torch.__version__,
            "torchvision": _tv_version(),
            "mlflow": mlflow.__version__,
            "device": device,
        })
    except Exception as exc:
        print(f"MLflow disabled: {exc}")

    best_path = args.output_dir / "best.pt"
    last_path = args.output_dir / "last.pt"
    bad_epochs = 0
    max_steps = int(tcfg.get("max_steps", 0)) or None

    for epoch in range(start_epoch, epochs):
        model.train()
        t0, run_loss, nb = time.time(), 0.0, 0
        for img, lbl in train_loader:
            img, lbl = img.to(device), lbl.to(device)
            logits = model(img)
            loss = segmentation_loss(logits, lbl, dice_weight=dice_w, ignore=ignore)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            run_loss += float(loss.item()) * img.shape[0]
            nb += img.shape[0]
            if max_steps and nb >= max_steps * bs:
                break
        train_loss = run_loss / max(nb, 1)

        val = evaluate(model, val_loader, device)

        if scheduler is not None:
            if sched_name == "plateau":
                scheduler.step(val["miou"])
            else:
                scheduler.step()

        print(f"epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val['loss']:.4f}  val_mIoU={val['miou']:.4f}  "
              f"({time.time()-t0:.1f}s)")

        if run is not None:
            mlflow.log_metrics({
                "train_loss": train_loss, "val_loss": val["loss"],
                "val_miou": val["miou"],
                "lr_encoder": optimizer.param_groups[0]["lr"],
                "lr_decoder": optimizer.param_groups[1]["lr"],
            }, step=epoch)

        save_checkpoint(last_path, model, optimizer, epoch, best_miou, cfg)
        if val["miou"] > best_miou:
            best_miou = val["miou"]
            bad_epochs = 0
            save_checkpoint(best_path, model, optimizer, epoch, best_miou, cfg)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping at epoch {epoch+1} (patience={patience})")
                break
        if max_steps and nb >= max_steps * bs:
            break

    if run is not None:
        for p in (best_path, last_path):
            if p.exists():
                mlflow.log_artifact(str(p), "checkpoints")
        mlflow.end_run()
    print(f"done. best_mIoU={best_miou:.4f}  checkpoints in {args.output_dir}")
    return 0


def _tv_version() -> str:
    try:
        import torchvision
        return torchvision.__version__
    except Exception:
        return "unavailable"


def _smoke_datasets(cfg: dict):
    """Tiny synthetic datasets for CPU plumbing verification (no TACO I/O)."""
    from torch.utils.data import TensorDataset

    g = torch.Generator().manual_seed(int(cfg["seed"]))
    n, c, h, w = 8, 4, 64, 64
    xs = torch.rand(n, c, h, w, generator=g)
    ys = torch.randint(0, 4, (n, h, w), generator=g)
    ys[:, :4, :4] = 255  # a little ignore-index coverage
    train_ds = TensorDataset(xs[:6], ys[:6])
    val_ds = TensorDataset(xs[6:], ys[6:])
    return train_ds, val_ds, {"mean": [0.0] * 4, "std": [1.0] * 4, "smoke": True}


if __name__ == "__main__":
    sys.exit(main())
