# Модуль оценки качества представлений на CIFAR-10 в едином протоколе (общие сплиты,
# бюджеты меток и сиды) для двух режимов тестирования:
# 1. --mode linear: линейный классификатор поверх замороженного энкодера (или случайного ViT без чекпоинта);
# 2. --mode supervised: обучение аналогичного ViT-классификатора с нуля (end-to-end) на размеченных данных.


import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data import (
    get_cifar10_datasets,
    get_or_create_nested_subsets,
)
from models import LinearClassifier, SupervisedViT, ViTEncoder

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join("data", "cifar10")
DEFAULT_OUTPUT_DIR = "results"


def resolve_path(path):
    """Разворачивает относительный путь от корня проекта."""
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return os.path.abspath(path)


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Linear probe or supervised-from-scratch evaluation on CIFAR-10"
    )
    parser.add_argument("--mode", type=str, default="linear", choices=["linear", "supervised"])
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Pretraining checkpoint for --mode linear (None = random encoder)")
    parser.add_argument("--method_name", type=str, default="ijepa",
                        help="Identifier for result logging in linear mode")
    parser.add_argument("--labels_per_class", type=int, default=200, choices=[10, 50, 200])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=None,
                        help="Default: 1e-3 for linear, 5e-4 for supervised")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42, help="Training / shuffling seed")
    parser.add_argument("--split_seed", type=int, default=42,
                        help="Fixed seed of the stratified 45k/5k train/val split")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Directory with CIFAR-10 .npy files (relative to project root or absolute)")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Fallback directory for nested_subsets.json")
    parser.add_argument("--subsets_file", type=str, default=None,
                        help="Explicit path to nested_subsets.json (default: <data_dir>/nested_subsets.json)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    if args.lr is None:
        args.lr = 1e-3 if args.mode == "linear" else 5e-4
    return args



# Общая подготовка данных


def prepare_nested_subsets(cfg, ds):
    
    # Загружает или создаёт вложенные подвыборки меток.

    # Сплит всегда строится по ``split_seed``, а подвыборки — с фиксированным
    # сидом 42, чтобы бюджеты 10/50/200 не зависели от сида обучения.
   
    data_dir = resolve_path(cfg.data_dir)
    output_dir = resolve_path(cfg.output_dir)

    full_targets = ds["raw_train_labels"][ds["train_indices"]]

    if cfg.subsets_file:
        subsets_file = resolve_path(cfg.subsets_file)
    else:
        subsets_file = os.path.join(data_dir, "nested_subsets.json")

    try:
        nested_subsets = get_or_create_nested_subsets(
            targets=full_targets,
            save_path=subsets_file,
            num_classes=10,
            counts=(10, 50, 200),
            seed=42,
        )
    except OSError as exc:
        # Каталог данных может быть только для чтения. Тогда кладём тот же
        # детерминированный JSON в output_dir, который точно доступен на запись.
        fallback = os.path.join(output_dir, "nested_subsets.json")
        print(f"Warning: cannot write {subsets_file} ({exc}); using {fallback}", flush=True)
        nested_subsets = get_or_create_nested_subsets(
            targets=full_targets,
            save_path=fallback,
            num_classes=10,
            counts=(10, 50, 200),
            seed=42,
        )

    if cfg.labels_per_class not in nested_subsets:
        raise ValueError(
            f"No subset for {cfg.labels_per_class} labels/class. "
            f"Available: {sorted(nested_subsets)}"
        )
    return nested_subsets


def build_loaders(cfg, ds, nested_subsets):
    subset_indices = nested_subsets[cfg.labels_per_class]
    probe_train_subset = Subset(ds["train_eval"], subset_indices)

    # Отдельный генератор, чтобы порядок батчей зависел только от cfg.seed.
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)

    train_loader = DataLoader(
        probe_train_subset, batch_size=cfg.batch_size, shuffle=True,
        pin_memory=True, generator=generator,
    )
    val_loader = DataLoader(ds["val"], batch_size=128, shuffle=False, pin_memory=True)
    test_loader = DataLoader(ds["test"], batch_size=128, shuffle=False, pin_memory=True)
    return train_loader, val_loader, test_loader



# Линейный зонд


def load_encoder_from_checkpoint(checkpoint_path, device):
  
    # Собирает стандартный ViT-энкодер и загружает в него лучшие доступные
    # веса из чекпоинта предобучения.

    # Порядок предпочтения:
    # target_encoder (I-JEPA) -> encoder (MAE) -> context_encoder -> весь state dict.
    
    encoder = ViTEncoder(
        img_size=32, patch_size=4, in_chans=3,
        embed_dim=128, depth=4, num_heads=4, mlp_ratio=4.0,
    )

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"]

        target_dict = {
            k.replace("target_encoder.", ""): v
            for k, v in state_dict.items() if k.startswith("target_encoder.")
        }
        mae_dict = {
            k.replace("encoder.", ""): v
            for k, v in state_dict.items() if k.startswith("encoder.")
        }
        context_dict = {
            k.replace("context_encoder.", ""): v
            for k, v in state_dict.items() if k.startswith("context_encoder.")
        }

        if target_dict:
            selected_dict = target_dict
        elif mae_dict:
            selected_dict = mae_dict
        elif context_dict:
            selected_dict = context_dict
        else:
            selected_dict = state_dict

        encoder.load_state_dict(selected_dict)
    elif checkpoint_path is not None:
        print(f"Warning: checkpoint not found at {checkpoint_path}; using random encoder.", flush=True)

    encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


def train_linear_probe(
    encoder, train_loader, val_loader, test_loader,
    num_classes=10, embed_dim=128, epochs=40, lr=1e-3, weight_decay=1e-4, device="cuda",
):
    classifier = LinearClassifier(embed_dim=embed_dim, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_classifier_weights = None

    for ep in range(1, epochs + 1):
        classifier.train()

        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.no_grad():
                feats = encoder.forward_features(imgs)

            logits = classifier(feats)
            loss = criterion(logits, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Валидация.
        classifier.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                feats = encoder.forward_features(imgs)
                logits = classifier(feats)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

        val_acc = val_correct / val_total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_classifier_weights = {k: v.cpu().clone() for k, v in classifier.state_dict().items()}

    # На тесте оцениваем ту версию, которая лучше всего показала себя на val.
    if best_classifier_weights is not None:
        classifier.load_state_dict(best_classifier_weights)

    classifier.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for imgs, targets in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            feats = encoder.forward_features(imgs)
            logits = classifier(feats)
            preds = logits.argmax(dim=-1)
            test_correct += (preds == targets).sum().item()
            test_total += targets.size(0)

    test_acc = test_correct / test_total
    return best_val_acc, test_acc


def run_linear(cfg, ds, nested_subsets):
    device = torch.device(cfg.device)
    train_loader, val_loader, test_loader = build_loaders(cfg, ds, nested_subsets)

    checkpoint_path = resolve_path(cfg.checkpoint) if cfg.checkpoint else None
    encoder = load_encoder_from_checkpoint(checkpoint_path, device)

    val_acc, test_acc = train_linear_probe(
        encoder=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_classes=10,
        embed_dim=128,
        epochs=cfg.epochs,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        device=device,
    )

    print(
        f"[{cfg.method_name} | {cfg.labels_per_class} labels/class | Seed {cfg.seed}] "
        f"-> Val Acc: {val_acc * 100:.2f}%, Test Acc: {test_acc * 100:.2f}%",
        flush=True,
    )
    return {
        "method": cfg.method_name,
        "labels_per_class": cfg.labels_per_class,
        "seed": cfg.seed,
        "val_acc": val_acc,
        "test_acc": test_acc,
    }


# Supervised-обучение с нуля


def run_supervised(cfg, ds, nested_subsets):
    device = torch.device(cfg.device)
    train_loader, val_loader, test_loader = build_loaders(cfg, ds, nested_subsets)

    model = SupervisedViT(
        img_size=32, patch_size=4, in_chans=3,
        embed_dim=128, depth=4, num_heads=4, mlp_ratio=4.0, num_classes=10,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_weights = None

    for ep in range(1, cfg.epochs + 1):
        model.train()
        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(imgs)
            loss = criterion(logits, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Валидация.
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = model(imgs)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

        val_acc = val_correct / val_total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Для теста возвращаем лучшую val-версию модели.
    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for imgs, targets in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(imgs)
            preds = logits.argmax(dim=-1)
            test_correct += (preds == targets).sum().item()
            test_total += targets.size(0)

    test_acc = test_correct / test_total
    print(
        f"[Supervised Scratch | {cfg.labels_per_class} labels/class | Seed {cfg.seed}] "
        f"-> Val Acc: {val_acc * 100:.2f}%, Test Acc: {test_acc * 100:.2f}%",
        flush=True,
    )
    return {
        "method": "Supervised ViT (from scratch)",
        "labels_per_class": cfg.labels_per_class,
        "seed": cfg.seed,
        "val_acc": val_acc,
        "test_acc": test_acc,
    }


# Точка входа


def run_evaluation(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    data_dir = resolve_path(cfg.data_dir)
    ds = get_cifar10_datasets(data_dir=data_dir, split_seed=cfg.split_seed)
    nested_subsets = prepare_nested_subsets(cfg, ds)

    if cfg.mode == "linear":
        return run_linear(cfg, ds, nested_subsets)
    return run_supervised(cfg, ds, nested_subsets)


if __name__ == "__main__":
    args = get_args()
    run_evaluation(args)
