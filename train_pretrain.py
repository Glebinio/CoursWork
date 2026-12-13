# Предобучение I-JEPA или MAE с реконструкцией пикселей



import argparse
import math
import os
import random
import time

import numpy as np
import torch
import yaml

from data import ContiguousBlockMasker, GPUBatchAugmenter, get_dataloaders
from models import IJEPAModel, MAEPixelModel
from utils import (
    ExperimentLogger,
    compute_coordinate_variance,
    compute_effective_rank,
    count_parameters,
    save_checkpoint,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join("data", "cifar10")
DEFAULT_OUTPUT_DIR = "results"


def resolve_path(path):
    # Разворачивает относительный путь от корня проекта
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return os.path.abspath(path)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Pretrain a ViT on CIFAR-10 with I-JEPA or MAE pixel reconstruction"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file")
    parser.add_argument("--method", type=str, default="ijepa", choices=["ijepa", "mae_pixel"])
    parser.add_argument("--mask_ratio", type=float, default=0.5, help="Target masking ratio (0.25, 0.5, 0.75)")
    parser.add_argument("--ema_momentum", type=float, default=0.996, help="EMA momentum (e.g. 0.99, 0.999)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42, help="Training / shuffling seed")
    parser.add_argument("--split_seed", type=int, default=42,
                        help="Fixed seed of the stratified 45k/5k train/val split")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Directory with CIFAR-10 .npy files (relative to project root or absolute)")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Directory for logs and checkpoints (relative to project root or absolute)")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def get_args(argv=None):
# Парсит аргументы командной строки с приоритетом над YAML-конфигурацией:
# параметры из файла используются как базовые, но любой явно переданный CLI-флаг их перезаписывает.

    args = build_parser().parse_args(argv)

    if args.config:
        config_path = resolve_path(args.config)
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}

        parser = build_parser()
        parser.set_defaults(**cfg_dict)
        args = parser.parse_args(argv)

    return args


def cosine_scheduler(base_value, final_value, epochs, niter_per_ep, warmup_epochs=0, start_warmup_value=0):
    warmup_schedule = []
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_epochs > 0:
        warmup_schedule = [
            start_warmup_value + (base_value - start_warmup_value) * (i / warmup_iters)
            for i in range(warmup_iters)
        ]

    iters = epochs * niter_per_ep - warmup_iters
    schedule = [
        final_value + 0.5 * (base_value - final_value) * (1 + math.cos(math.pi * i / iters))
        for i in range(iters)
    ]
    return warmup_schedule + schedule


def train_one_epoch(
    model, dataloader, optimizer, lr_schedule, epoch, niter_per_ep,
    masker, augmenter, method, device, ema_momentum,
):
    model.train()
    total_loss = 0.0
    actual_mask_ratios = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for it, (images, _) in enumerate(dataloader):
        step = epoch * niter_per_ep + it
        current_lr = lr_schedule[step]
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        images = images.to(device, non_blocking=True)
        images = augmenter(images)
        B = images.shape[0]

        context_idx, target_idx, act_ratio = masker(B, device=device)
        actual_mask_ratios.append(act_ratio)

        optimizer.zero_grad()

        if method == "ijepa":
            outputs = model(images, context_idx, target_idx)
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
            model.update_target_encoder(ema_momentum)
        elif method == "mae_pixel":
            outputs = model(images, context_idx, target_idx)
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
        else:
            raise ValueError(f"Unknown method: {method}")

        total_loss += loss.item()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    epoch_duration = time.perf_counter() - start_time
    avg_loss = total_loss / len(dataloader)
    avg_mask_ratio = sum(actual_mask_ratios) / len(actual_mask_ratios)

    return avg_loss, avg_mask_ratio, epoch_duration


@torch.no_grad()
def evaluate_val(model, val_loader, masker, method, device):
    """Считает val-loss, дисперсию координат и эффективный ранг."""
    model.eval()
    total_loss = 0.0
    all_features = []

    encoder = model.target_encoder if method == "ijepa" else model.encoder

    for images, _ in val_loader:
        images = images.to(device, non_blocking=True)
        B = images.shape[0]

        context_idx, target_idx, _ = masker(B, device=device)
        outputs = model(images, context_idx, target_idx)
        total_loss += outputs["loss"].item()

        features = encoder.forward_features(images)
        all_features.append(features.cpu())

    avg_val_loss = total_loss / len(val_loader)
    all_features = torch.cat(all_features, dim=0)

    var_metrics = compute_coordinate_variance(all_features)
    eff_rank = compute_effective_rank(all_features)

    return avg_val_loss, var_metrics, eff_rank


def run_pretraining(cfg):
    # Полная воспроизводимость: сиды Python, NumPy и PyTorch.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device(cfg.device)
    data_dir = resolve_path(cfg.data_dir)
    output_dir = resolve_path(cfg.output_dir)

    print(f"--- Starting Pretraining: {cfg.exp_name} on {device} ---", flush=True)
    print(f"Data dir: {data_dir}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)

    # Загрузчики: split_seed фиксирован, а seed управляет перемешиванием.
    train_loader, val_loader, _, _ = get_dataloaders(
        data_dir=data_dir,
        batch_size=cfg.batch_size,
        num_workers=0,
        split_seed=cfg.split_seed,
        seed=cfg.seed,
    )
    niter_per_ep = len(train_loader)

    masker = ContiguousBlockMasker(grid_size=8, target_ratio=cfg.mask_ratio)
    augmenter = GPUBatchAugmenter(padding=4)

    # Модель.
    if cfg.method == "ijepa":
        model = IJEPAModel(
            img_size=32, patch_size=4, in_chans=3, embed_dim=128, depth=4,
            num_heads=4, mlp_ratio=4.0, pred_dim=128, pred_depth=2,
            ema_momentum=cfg.ema_momentum,
        )
    else:
        model = MAEPixelModel(
            img_size=32, patch_size=4, in_chans=3, embed_dim=128, depth=4,
            num_heads=4, mlp_ratio=4.0, decoder_depth=2, norm_pix_loss=True,
        )

    model.to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: Total = {total_params:,}, Trainable = {trainable_params:,}", flush=True)

    # Оптимизатор и расписание LR.
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lr_schedule = cosine_scheduler(
        base_value=cfg.lr, final_value=cfg.min_lr, epochs=cfg.epochs,
        niter_per_ep=niter_per_ep, warmup_epochs=cfg.warmup_epochs,
    )

    log_dir = os.path.join(output_dir, "logs")
    ckpt_dir = os.path.join(output_dir, "checkpoints", cfg.exp_name)
    logger = ExperimentLogger(log_dir=log_dir, experiment_name=cfg.exp_name)

    best_val_loss = float("inf")
    total_train_time = 0.0

    # Оцениваем метрики до начала обучения (эпоха 0).
    val_loss_0, var_metrics_0, eff_rank_0 = evaluate_val(model, val_loader, masker, cfg.method, device)
    logger.log({
        "epoch": 0,
        "step": 0,
        "train_loss": val_loss_0,
        "val_loss": val_loss_0,
        "lr": cfg.lr,
        "actual_mask_ratio": cfg.mask_ratio,
        "coord_var_mean": var_metrics_0["coord_var_mean"],
        "coord_var_min": var_metrics_0["coord_var_min"],
        "coord_std_mean": var_metrics_0["coord_std_mean"],
        "effective_rank": eff_rank_0,
        "epoch_time_sec": 0.0,
        "total_time_sec": 0.0,
    })
    logger.print_latest()

    for epoch in range(1, cfg.epochs + 1):
        train_loss, act_mask_ratio, epoch_sec = train_one_epoch(
            model=model, dataloader=train_loader, optimizer=optimizer,
            lr_schedule=lr_schedule, epoch=epoch - 1, niter_per_ep=niter_per_ep,
            masker=masker, augmenter=augmenter, method=cfg.method,
            device=device, ema_momentum=cfg.ema_momentum,
        )
        total_train_time += epoch_sec

        # Валидация и метрики коллапса.
        val_loss, var_metrics, eff_rank = evaluate_val(model, val_loader, masker, cfg.method, device)

        current_lr = lr_schedule[(epoch - 1) * niter_per_ep]
        metrics = {
            "epoch": epoch,
            "step": epoch * niter_per_ep,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": current_lr,
            "actual_mask_ratio": act_mask_ratio,
            "coord_var_mean": var_metrics["coord_var_mean"],
            "coord_var_min": var_metrics["coord_var_min"],
            "coord_std_mean": var_metrics["coord_std_mean"],
            "effective_rank": eff_rank,
            "epoch_time_sec": epoch_sec,
            "total_time_sec": total_train_time,
        }
        logger.log(metrics)
        if epoch % 5 == 0 or epoch == cfg.epochs:
            logger.print_latest()

        meta = {
            "method": cfg.method,
            "mask_ratio": cfg.mask_ratio,
            "ema_momentum": cfg.ema_momentum,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        }

        # Сохраняем последний чекпоинт.
        save_checkpoint(
            path=os.path.join(ckpt_dir, "last_checkpoint.pt"),
            model=model, optimizer=optimizer,
            epoch=epoch, step=epoch * niter_per_ep, metrics=metrics,
            base_model_name="ViT-CIFAR10-4x4-d128-h4-b4", extra_metadata=meta,
        )

        # А если val-loss улучшился — сохраняем ещё и лучший.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=os.path.join(ckpt_dir, "best_checkpoint.pt"),
                model=model, optimizer=optimizer,
                epoch=epoch, step=epoch * niter_per_ep, metrics=metrics,
                base_model_name="ViT-CIFAR10-4x4-d128-h4-b4", extra_metadata=meta,
            )

    print(
        f"Pretraining {cfg.exp_name} completed in {total_train_time:.1f}s. "
        f"Best Val Loss: {best_val_loss:.4f}",
        flush=True,
    )
    return os.path.join(ckpt_dir, "best_checkpoint.pt")


if __name__ == "__main__":
    args = get_args()
    if args.exp_name is None:
        args.exp_name = f"{args.method}_mask{int(args.mask_ratio * 100)}_ema{args.ema_momentum}"
    run_pretraining(args)
