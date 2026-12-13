# Модуль генерации иллюстраций и качественного анализа представлений I-JEPA / MAE.
# Поддерживаемые режимы (--task):
# - curves: динамика train/val loss и метрик коллапса (Coord Var, Effective Rank) по эпохам;
# - downstream: сравнительные диаграммы точности линейного зондирования (mean ± std);
# - masks: визуализация связных блочных масок для долей 25%, 50% и 75%;
# - mae: сравнение оригинала, замаскированного входа и пиксельной реконструкции MAE;
# - nn: поиск ближайших соседей в пространстве признаков (обученный энкодер vs Random ViT);
# - jepa: теплокарты ошибки/точности предсказания скрытых представлений I-JEPA;
# - demo: демонстрационный инференс I-JEPA на одиночном изображении.


import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data import (
    CIFAR10_CLASSES,
    CIFAR10_TRAIN_MEAN,
    CIFAR10_TRAIN_STD,
    DEFAULT_DATA_DIR,
    ContiguousBlockMasker,
    get_cifar10_datasets,
)
from models import IJEPAModel, MAEPixelModel, ViTEncoder, patchify, unpatchify

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results")
DEFAULT_JEPA_CKPT = os.path.join(DEFAULT_OUTPUT_DIR, "checkpoints", "jepa_mask50_ema0999", "best_checkpoint.pt")
DEFAULT_MAE_CKPT = os.path.join(DEFAULT_OUTPUT_DIR, "checkpoints", "mae_pixel_mask50", "best_checkpoint.pt")


def resolve_path(path):
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return os.path.abspath(path)


def unnormalize(tensor):
    """Возвращает денормализованный тензор CIFAR-10 в диапазон [0, 1]."""
    mean = torch.tensor(CIFAR10_TRAIN_MEAN).view(3, 1, 1).to(tensor.device)
    std = torch.tensor(CIFAR10_TRAIN_STD).view(3, 1, 1).to(tensor.device)
    img = tensor * std + mean
    return torch.clamp(img, 0.0, 1.0)



# Кривые предобучения и сравнение downstream-результатов


def plot_pretraining_curves(log_dir, output_dir):
    """Строит кривые train/val loss и метрики коллапса по эпохам."""
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.isdir(log_dir):
        print(f"Log directory not found: {log_dir}")
        return

    log_files = [f for f in os.listdir(log_dir) if f.endswith("_log.json")]
    if not log_files:
        print("No log files found in", log_dir)
        return

    data = {}
    for lf in log_files:
        name = lf.replace("_log.json", "")
        with open(os.path.join(log_dir, lf), "r", encoding="utf-8") as f:
            data[name] = json.load(f)

    # 1. Кривые loss.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for name, history in data.items():
        epochs = [entry["epoch"] for entry in history]
        train_loss = [entry["train_loss"] for entry in history]
        val_loss = [entry["val_loss"] for entry in history]
        ax1.plot(epochs, train_loss, label=f"{name} (Train)", alpha=0.85)
        ax2.plot(epochs, val_loss, label=f"{name} (Val)", alpha=0.85)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss vs Epoch")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Loss")
    ax2.set_title("Validation Loss vs Epoch")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curves.png"), dpi=200)
    plt.close()

    # 2. Метрики коллапса.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for name, history in data.items():
        epochs = [entry["epoch"] for entry in history]
        coord_var = [entry.get("coord_var_mean", 0) for entry in history]
        eff_rank = [entry.get("effective_rank", 0) for entry in history]
        ax1.plot(epochs, coord_var, label=name, marker="o", markersize=3, alpha=0.85)
        ax2.plot(epochs, eff_rank, label=name, marker="s", markersize=3, alpha=0.85)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Coordinate Variance")
    ax1.set_title("Feature Dimension Variance (Higher prevents dimensional collapse)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Effective Rank (max = 128)")
    ax2.set_title("Representation Covariance Effective Rank")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "collapse_metrics.png"), dpi=200)
    plt.close()
    print("Pretraining curves saved.")


def plot_downstream_results(results_summary, output_dir):
# Строит сгруппированную столбчатую диаграмму итоговой точности классификации
# (mean ± std) для разных объёмов размеченных данных (10, 50, 200 меток на класс).
# Вход: results_summary — список словарей с полями method, labels_per_class, mean_acc, std_acc.

    os.makedirs(output_dir, exist_ok=True)
    if not results_summary:
        print("No downstream results to plot.")
        return

    labels = [10, 50, 200]
    methods = sorted(set(r["method"] for r in results_summary))

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(labels))
    width = 0.8 / len(methods)

    for i, m in enumerate(methods):
        subset = [r for r in results_summary if r["method"] == m]
        subset = sorted(subset, key=lambda k: k["labels_per_class"])
        means = [s["mean_acc"] * 100 for s in subset]
        stds = [s["std_acc"] * 100 for s in subset]
        offset = (i - len(methods) / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=m, alpha=0.85)

    ax.set_xlabel("Labels per Class (Budget: 100, 500, 2000 total)")
    ax.set_ylabel("Top-1 Test Accuracy (%)")
    ax.set_title("Downstream Linear Probing Accuracy across Label Budgets (Mean ± Std)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l} labels/cls\n({l * 10} total)" for l in labels])
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "downstream_accuracy_comparison.png"), dpi=200)
    plt.close()
    print("Downstream comparison plot saved.")



# Примеры масок


def visualize_masks(output_dir, data_dir=DEFAULT_DATA_DIR, split_seed=42, seed=42):
    """Показывает, как выглядят связные маски 25%, 50% и 75% на картинках CIFAR-10."""
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(seed)
    ds = get_cifar10_datasets(data_dir=data_dir, split_seed=split_seed)
    val_loader = torch.utils.data.DataLoader(ds["val"], batch_size=6, shuffle=False)
    images, _ = next(iter(val_loader))

    ratios = [0.25, 0.50, 0.75]
    fig, axes = plt.subplots(len(ratios) + 1, 6, figsize=(14, 2.5 * (len(ratios) + 1)))

    # Оригинальные картинки.
    for j in range(6):
        img_np = unnormalize(images[j]).permute(1, 2, 0).numpy()
        axes[0, j].imshow(img_np)
        axes[0, j].axis("off")
        if j == 0:
            axes[0, j].set_title("Original", fontsize=11, fontweight="bold")

    # Варианты с маской.
    for i, r in enumerate(ratios):
        masker = ContiguousBlockMasker(grid_size=8, target_ratio=r)
        _, target_indices, act_ratio = masker(6)

        for j in range(6):
            img = unnormalize(images[j]).clone()  # (3, 32, 32)
            for idx in target_indices[j].numpy():
                row = (idx // 8) * 4
                col = (idx % 8) * 4
                img[:, row:row + 4, col:col + 4] = 0.25  # тёмно-серый цвет маски

            axes[i + 1, j].imshow(img.permute(1, 2, 0).numpy())
            axes[i + 1, j].axis("off")
            if j == 0:
                axes[i + 1, j].set_title(
                    f"Target Mask ~{int(r * 100)}%\n(Act: {act_ratio * 100:.1f}%)",
                    fontsize=10, fontweight="bold",
                )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mask_examples.png"), dpi=200)
    plt.close()
    print("Mask examples visualization saved.")



# Реконструкции MAE


def visualize_pixel_reconstructions(
    mae_model, device, output_dir, data_dir=DEFAULT_DATA_DIR, split_seed=42, seed=42,
):
    """Показывает оригинал, замаскированный контекст и реконструкцию MAE."""
    os.makedirs(output_dir, exist_ok=True)
    mae_model.eval()
    ds = get_cifar10_datasets(data_dir=data_dir, split_seed=split_seed)
    loader = torch.utils.data.DataLoader(ds["val"], batch_size=8, shuffle=False)
    images, _ = next(iter(loader))
    images = images.to(device)

    masker = ContiguousBlockMasker(grid_size=8, target_ratio=0.5)
    ctx_idx, tgt_idx, _ = masker(8)
    ctx_idx = ctx_idx.to(device)
    tgt_idx = tgt_idx.to(device)

    with torch.no_grad():
        out = mae_model(images, ctx_idx, tgt_idx)
        pred_pixels = out["pred_pixels"]

    # Собираем полные картинки обратно из патчей.
    all_patches = patchify(images, patch_size=4)  # (B, 64, 48)
    recon_patches = all_patches.clone()

    if mae_model.norm_pix_loss:
        target_orig = all_patches[torch.arange(8).unsqueeze(1), tgt_idx]
        mean = target_orig.mean(dim=-1, keepdim=True)
        var = target_orig.var(dim=-1, keepdim=True)
        pred_denorm = pred_pixels * ((var + 1e-6) ** 0.5) + mean
        recon_patches[torch.arange(8).unsqueeze(1), tgt_idx] = pred_denorm
    else:
        recon_patches[torch.arange(8).unsqueeze(1), tgt_idx] = pred_pixels

    recon_imgs = unpatchify(recon_patches, patch_size=4, img_size=32)

    # Картинки с маской — для наглядности.
    masked_imgs = images.clone()
    for b in range(8):
        for idx in tgt_idx[b].cpu().numpy():
            r = (idx // 8) * 4
            c = (idx % 8) * 4
            masked_imgs[b, :, r:r + 4, c:c + 4] = 0.0

    fig, axes = plt.subplots(3, 8, figsize=(16, 6))
    for b in range(8):
        axes[0, b].imshow(unnormalize(images[b]).permute(1, 2, 0).cpu().numpy())
        axes[0, b].axis("off")
        if b == 0:
            axes[0, b].set_title("Original", fontsize=11, fontweight="bold")

        axes[1, b].imshow(unnormalize(masked_imgs[b]).permute(1, 2, 0).cpu().numpy())
        axes[1, b].axis("off")
        if b == 0:
            axes[1, b].set_title("Masked Context", fontsize=11, fontweight="bold")

        axes[2, b].imshow(unnormalize(recon_imgs[b]).permute(1, 2, 0).cpu().numpy())
        axes[2, b].axis("off")
        if b == 0:
            axes[2, b].set_title("MAE Reconstruction", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mae_pixel_reconstructions.png"), dpi=200)
    plt.close()
    print("MAE pixel reconstruction visualization saved.")


# Ближайшие соседи


def visualize_nearest_neighbors(
    encoder, random_encoder, device, output_dir,
    data_dir=DEFAULT_DATA_DIR, split_seed=42, num_queries=5, top_k=5,
):
    """Ищет top-k ближайших соседей для обученного и случайного энкодера."""
    os.makedirs(output_dir, exist_ok=True)
    encoder.eval()
    random_encoder.eval()

    ds = get_cifar10_datasets(data_dir=data_dir, split_seed=split_seed)
    test_loader = torch.utils.data.DataLoader(ds["test"], batch_size=256, shuffle=False)

    all_test_imgs = []
    all_test_labels = []
    trained_feats = []
    random_feats = []

    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device)
            all_test_imgs.append(imgs.cpu())
            all_test_labels.append(lbls)

            tf = encoder.forward_features(imgs)
            rf = random_encoder.forward_features(imgs)

            trained_feats.append(F.normalize(tf, dim=-1).cpu())
            random_feats.append(F.normalize(rf, dim=-1).cpu())

    test_imgs = torch.cat(all_test_imgs, dim=0)
    test_labels = torch.cat(all_test_labels, dim=0)
    trained_feats = torch.cat(trained_feats, dim=0)
    random_feats = torch.cat(random_feats, dim=0)

    # Пять разных запросов — специально из разных классов.
    query_indices = [10, 150, 300, 450, 600]

    fig, axes = plt.subplots(num_queries, 1 + top_k * 2, figsize=(18, 2.5 * num_queries))

    for q_idx, q_i in enumerate(query_indices):
        q_img = unnormalize(test_imgs[q_i]).permute(1, 2, 0).numpy()
        q_label = CIFAR10_CLASSES[test_labels[q_i].item()]

        # Картинка-запрос.
        axes[q_idx, 0].imshow(q_img)
        axes[q_idx, 0].set_title(f"Query:\n{q_label}", fontsize=9, fontweight="bold")
        axes[q_idx, 0].axis("off")

        # Соседи обученного энкодера.
        q_t_feat = trained_feats[q_i].unsqueeze(0)
        sim_t = torch.mm(q_t_feat, trained_feats.t()).squeeze(0)
        sim_t[q_i] = -1.0  # исключаем сам запрос
        top_t = torch.topk(sim_t, top_k).indices.numpy()

        for k in range(top_k):
            idx = top_t[k]
            nn_img = unnormalize(test_imgs[idx]).permute(1, 2, 0).numpy()
            nn_lbl = CIFAR10_CLASSES[test_labels[idx].item()]
            col = 1 + k
            axes[q_idx, col].imshow(nn_img)
            axes[q_idx, col].axis("off")
            axes[q_idx, col].set_title(f"JEPA NN{k + 1}\n{nn_lbl} ({sim_t[idx]:.2f})", fontsize=8)

        # Соседи случайного энкодера.
        q_r_feat = random_feats[q_i].unsqueeze(0)
        sim_r = torch.mm(q_r_feat, random_feats.t()).squeeze(0)
        sim_r[q_i] = -1.0
        top_r = torch.topk(sim_r, top_k).indices.numpy()

        for k in range(top_k):
            idx = top_r[k]
            nn_img = unnormalize(test_imgs[idx]).permute(1, 2, 0).numpy()
            nn_lbl = CIFAR10_CLASSES[test_labels[idx].item()]
            col = 1 + top_k + k
            axes[q_idx, col].imshow(nn_img)
            axes[q_idx, col].axis("off")
            axes[q_idx, col].set_title(f"Random NN{k + 1}\n{nn_lbl} ({sim_r[idx]:.2f})", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "nearest_neighbors_comparison.png"), dpi=200)
    plt.close()
    print("Nearest neighbors visualization saved.")



# Предсказания I-JEPA


def visualize_jepa_predictions(
    jepa_model, device, output_dir, data_dir=DEFAULT_DATA_DIR, split_seed=42, seed=42,
):
    """Показывает предсказания I-JEPA и теплокарты косинусного сходства."""
    os.makedirs(output_dir, exist_ok=True)
    jepa_model.eval()
    ds = get_cifar10_datasets(data_dir=data_dir, split_seed=split_seed)
    loader = torch.utils.data.DataLoader(ds["val"], batch_size=6, shuffle=False)
    images, _ = next(iter(loader))
    images = images.to(device)

    masker = ContiguousBlockMasker(grid_size=8, target_ratio=0.5)
    ctx_idx, tgt_idx, _ = masker(6)
    ctx_idx = ctx_idx.to(device)
    tgt_idx = tgt_idx.to(device)

    with torch.no_grad():
        out = jepa_model(images, ctx_idx, tgt_idx)
        pred_rep = out["pred_rep"]      # (B, N_target, D)
        target_rep = out["target_rep"]  # (B, N_target, D)

        cos_sim_per_patch = F.cosine_similarity(pred_rep, target_rep, dim=-1).cpu().numpy()

    fig, axes = plt.subplots(3, 6, figsize=(15, 7.5))
    for b in range(6):
        # 1. Исходная картинка.
        axes[0, b].imshow(unnormalize(images[b]).permute(1, 2, 0).cpu().numpy())
        axes[0, b].axis("off")
        if b == 0:
            axes[0, b].set_title("Input Image", fontsize=11, fontweight="bold")

        # 2. Картинка с маской: видно, что доступно энкодеру, а что нужно предсказать.
        masked_img = images[b].clone()
        for idx in tgt_idx[b].cpu().numpy():
            r = (idx // 8) * 4
            c = (idx % 8) * 4
            masked_img[:, r:r + 4, c:c + 4] = 0.2
        axes[1, b].imshow(unnormalize(masked_img).permute(1, 2, 0).cpu().numpy())
        axes[1, b].axis("off")
        if b == 0:
            axes[1, b].set_title("Masked Context", fontsize=11, fontweight="bold")

        # 3. Теплокарта точности предсказания по сетке 8x8.
        heatmap = np.zeros((8, 8))
        for p_idx, global_idx in enumerate(tgt_idx[b].cpu().numpy()):
            r = global_idx // 8
            c = global_idx % 8
            heatmap[r, c] = cos_sim_per_patch[b, p_idx]

        axes[2, b].imshow(heatmap, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[2, b].axis("off")
        mean_sim = np.mean(cos_sim_per_patch[b])
        axes[2, b].set_title(f"Target CosSim\nMean: {mean_sim:.3f}", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "jepa_latent_predictions.png"), dpi=200)
    plt.close()
    print("JEPA representation predictions visualization saved.")



# Демо-инференс


def run_demo(
    checkpoint_path=None,
    data_dir=DEFAULT_DATA_DIR,
    output_path=None,
    sample_idx=42,
    device=None,
):
    """Демо-инференс I-JEPA на одной картинке с теплокартой точности предсказания."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = resolve_path(checkpoint_path) if checkpoint_path else DEFAULT_JEPA_CKPT
    output_path = resolve_path(output_path) if output_path else os.path.join(
        DEFAULT_OUTPUT_DIR, "figures", "demo_application.png"
    )
    print(f"Loading I-JEPA checkpoint from: {checkpoint_path}")

    model = IJEPAModel(
        img_size=32, patch_size=4, in_chans=3, embed_dim=128, depth=4,
        num_heads=4, mlp_ratio=4.0, pred_dim=128, pred_depth=2,
    ).to(device)

    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print("Model weights successfully loaded!")
    else:
        print("Warning: checkpoint not found, running demo with an initialized model.")

    model.eval()

    # Загружаем тестовый пример CIFAR-10.
    ds = get_cifar10_datasets(data_dir=data_dir, split_seed=42)
    image, label = ds["test"][sample_idx]
    image = image.unsqueeze(0).to(device)  # (1, 3, 32, 32)
    class_name = CIFAR10_CLASSES[label]

    # Генерируем связную маску на 50%.
    masker = ContiguousBlockMasker(grid_size=8, target_ratio=0.5)
    ctx_idx, tgt_idx, act_ratio = masker(1, device=device)

    with torch.no_grad():
        outputs = model(image, ctx_idx, tgt_idx)
        loss = outputs["loss"].item()
        cos_sim = outputs["cos_sim"].item()
        pred_rep = outputs["pred_rep"][0]
        target_rep = outputs["target_rep"][0]

    patch_sims = F.cosine_similarity(pred_rep, target_rep, dim=-1).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # 1. Исходная картинка.
    axes[0].imshow(unnormalize(image[0]).permute(1, 2, 0).cpu().numpy())
    axes[0].set_title(f"Original Input\nClass: {class_name}", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # 2. Контекст: то, что реально видит энкодер.
    masked_img = image[0].clone()
    for idx in tgt_idx[0].cpu().numpy():
        r = (idx // 8) * 4
        c = (idx % 8) * 4
        masked_img[:, r:r + 4, c:c + 4] = 0.2
    axes[1].imshow(unnormalize(masked_img).permute(1, 2, 0).cpu().numpy())
    axes[1].set_title(
        f"Masked Context (~{act_ratio * 100:.0f}% Target)\nVisible to Encoder",
        fontsize=11, fontweight="bold",
    )
    axes[1].axis("off")

    # 3. Теплокарта точности предсказания.
    heatmap = np.zeros((8, 8))
    for p_idx, global_idx in enumerate(tgt_idx[0].cpu().numpy()):
        r = global_idx // 8
        c = global_idx % 8
        heatmap[r, c] = patch_sims[p_idx]

    im = axes[2].imshow(heatmap, cmap="viridis", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title(
        f"Latent Prediction Fidelity\nMean CosSim: {cos_sim:.3f} | Huber Loss: {loss:.4f}",
        fontsize=11, fontweight="bold",
    )
    axes[2].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Demo application visual result saved to: {output_path}")



# Вспомогательные функции для CLI


def _load_model_weights(model, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def _read_summary_csv(csv_path):
    records = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            records.append({
                "method": row["method"],
                "labels_per_class": int(float(row["labels_per_class"])),
                "mean_acc": float(row["mean_acc"]),
                "std_acc": float(row["std_acc"]),
            })
    return records


def build_parser():
    parser = argparse.ArgumentParser(description="Visualizations and demo inference")
    parser.add_argument(
        "--task", required=True,
        choices=["curves", "downstream", "masks", "mae", "nn", "jepa", "demo"],
    )
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log_dir", type=str, default=None)
    parser.add_argument("--figures_dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint for mae / jepa / nn / demo tasks")
    parser.add_argument("--results_csv", type=str, default=None,
                        help="Summary CSV for the downstream task")
    parser.add_argument("--sample_idx", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    output_dir = resolve_path(args.output_dir)
    figures_dir = resolve_path(args.figures_dir) if args.figures_dir else os.path.join(output_dir, "figures")
    log_dir = resolve_path(args.log_dir) if args.log_dir else os.path.join(output_dir, "logs")
    data_dir = resolve_path(args.data_dir)

    if args.task == "curves":
        plot_pretraining_curves(log_dir=log_dir, output_dir=figures_dir)

    elif args.task == "downstream":
        csv_path = resolve_path(args.results_csv) if args.results_csv else os.path.join(
            output_dir, "tables", "downstream_summary.csv"
        )
        if not os.path.exists(csv_path):
            print(f"Summary CSV not found: {csv_path}")
            return
        plot_downstream_results(_read_summary_csv(csv_path), output_dir=figures_dir)

    elif args.task == "masks":
        visualize_masks(output_dir=figures_dir, data_dir=data_dir)

    elif args.task == "mae":
        ckpt_path = resolve_path(args.checkpoint) if args.checkpoint else DEFAULT_MAE_CKPT
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}")
            return
        device = torch.device(args.device)
        model = MAEPixelModel().to(device)
        _load_model_weights(model, ckpt_path, device)
        visualize_pixel_reconstructions(model, device=device, output_dir=figures_dir, data_dir=data_dir)

    elif args.task == "jepa":
        ckpt_path = resolve_path(args.checkpoint) if args.checkpoint else DEFAULT_JEPA_CKPT
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}")
            return
        device = torch.device(args.device)
        model = IJEPAModel().to(device)
        _load_model_weights(model, ckpt_path, device)
        visualize_jepa_predictions(model, device=device, output_dir=figures_dir, data_dir=data_dir)

    elif args.task == "nn":
        ckpt_path = resolve_path(args.checkpoint) if args.checkpoint else DEFAULT_JEPA_CKPT
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}")
            return
        device = torch.device(args.device)
        model = IJEPAModel().to(device)
        _load_model_weights(model, ckpt_path, device)
        encoder = model.target_encoder
        random_encoder = ViTEncoder().to(device)
        visualize_nearest_neighbors(
            encoder, random_encoder, device=device,
            output_dir=figures_dir, data_dir=data_dir,
        )

    elif args.task == "demo":
        run_demo(
            checkpoint_path=args.checkpoint,
            data_dir=data_dir,
            output_path=os.path.join(figures_dir, "demo_application.png"),
            sample_idx=args.sample_idx,
            device=args.device,
        )


if __name__ == "__main__":
    main()
