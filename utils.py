"""
Вспомогательный модуль (utils.py) для управления экспериментами:
Диагностика коллапса представлений (Effective Rank, Coordinate Variance);
Расчёт точности (Accuracy) и числа параметров модели;
Сохранение/восстановление чекпоинтов с фиксацией состояний генераторов случайных чисел;
Запись метрик обучения в форматы CSV и JSON.
"""


import csv
import json
import os
import random

import numpy as np
import torch



# Метрики представлений и коллапса

def compute_coordinate_variance(features):
   
    # Считает дисперсию и стандартное отклонение по каждой координате
    # представления.

    # features: тензор формы (N, D)
    
    if isinstance(features, np.ndarray):
        features = torch.tensor(features)

    var_per_dim = torch.var(features, dim=0, unbiased=True)  # (D,)
    std_per_dim = torch.std(features, dim=0, unbiased=True)  # (D,)

    return {
        "coord_var_mean": float(var_per_dim.mean().item()),
        "coord_var_min": float(var_per_dim.min().item()),
        "coord_std_mean": float(std_per_dim.mean().item()),
        "coord_std_min": float(std_per_dim.min().item()),
    }


def compute_effective_rank(features, eps=1e-12):
  # Вычисляет эффективный ранг (Roy & Vetterli, 2007) ковариационной матрицы признаков.
# Вход: features — матрица представлений размером (N, D), где D=128 (размерность эмбеддинга).
# Возвращает значение в диапазоне [1, D]: чем выше ранг, тем больше измерений задействует
# модель и тем слабее выражен размерный коллапс представлений.

    if isinstance(features, np.ndarray):
        features = torch.tensor(features)

    features = features.float()
    N, D = features.shape

    # Центрируем признаки.
    mean = features.mean(dim=0, keepdim=True)
    centered = features - mean

    # Ковариационная матрица: (D, D).
    cov = torch.mm(centered.t(), centered) / (N - 1)

    # Сингулярные числа ковариационной матрицы.
    try:
        singular_values = torch.linalg.svdvals(cov)
    except Exception:
        # Если SVD на GPU почему-то падает — спокойно уходим в numpy.
        singular_values = torch.tensor(np.linalg.svd(cov.cpu().numpy(), compute_uv=False))

    s_sum = singular_values.sum()
    if s_sum <= eps:
        return 1.0  # полный коллапс

    # Нормируем сингулярные числа в распределение.
    p = singular_values / s_sum
    p = torch.clamp(p, min=eps)
    entropy = -torch.sum(p * torch.log(p))
    effective_rank = torch.exp(entropy).item()

    return float(min(effective_rank, float(D)))


# Accuracy и подсчёт параметров


def compute_accuracy(logits, targets):
    # Top-1 accuracy классификации
    preds = torch.argmax(logits, dim=-1)
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return float(correct / total) if total > 0 else 0.0


def count_parameters(model):
    # Возвращает общее и обучаемое число параметров
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params



# Сохранение и загрузка чекпоинтов


def save_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    epoch=0,
    step=0,
    metrics=None,
    base_model_name="ViT-4x4-d128-h4-b4",
    extra_metadata=None,
):

    # Сохраняет полный чекпоинт, по которому можно продолжить обучение:
    # - веса модели, оптимизатора и шедулера;
    # - эпоху, шаг и метрики;
    # - состояния RNG Python, NumPy, PyTorch CPU и CUDA;
    # - имя базовой модели и дополнительные метаданные.

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    rng_states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_states["torch_cuda"] = torch.cuda.get_rng_state_all()

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "step": step,
        "metrics": metrics or {},
        "base_model": base_model_name,
        "rng_states": rng_states,
        "extra_metadata": extra_metadata or {},
    }

    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu", restore_rng=True):
    # Загружает чекпоинт и, если нужно, восстанавливает оптимизатор
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if restore_rng and "rng_states" in checkpoint:
        rng = checkpoint["rng_states"]
        if "python" in rng:
            random.setstate(rng["python"])
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "torch" in rng:
            torch.set_rng_state(rng["torch"])
        if "torch_cuda" in rng and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(rng["torch_cuda"])
            except Exception:
                pass

    return checkpoint



# Логгер в CSV и JSON


class ExperimentLogger:
#    Пишет метрики эксперимента сразу в CSV и JSON

    def __init__(self, log_dir, experiment_name):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        os.makedirs(log_dir, exist_ok=True)

        self.csv_path = os.path.join(log_dir, f"{experiment_name}_log.csv")
        self.json_path = os.path.join(log_dir, f"{experiment_name}_log.json")
        self.history = []
        self._csv_header_written = os.path.exists(self.csv_path)

    def log(self, metrics: dict):
        self.history.append(metrics)

        # Обновляем JSON.
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        # Дописываем строку в CSV.
        fieldnames = list(metrics.keys())
        file_exists = os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists or not self._csv_header_written:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(metrics)

    def print_latest(self):
        if not self.history:
            return
        latest = self.history[-1]
        msg = " | ".join(
            f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in latest.items()
        )
        print(f"[{self.experiment_name}] {msg}")
