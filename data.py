import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Константы
CIFAR10_TRAIN_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_TRAIN_STD = [0.2470, 0.2435, 0.2616]

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "cifar10")

# Валидационный сплит с этим сидом.
DEFAULT_SPLIT_SEED = 42
DEFAULT_SUBSET_SEED = 42


# Аугментация 


class GPUBatchAugmenter:

    def __init__(self, padding=4):
        self.padding = padding

    def __call__(self, x):
        B, C, H, W = x.shape
        # Случайно отражаем половину батча по горизонтали.
        flip_mask = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
        x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)

        # Случайный кроп
        pad = self.padding
        padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        dy = torch.randint(0, 2 * pad + 1, (1,)).item()
        dx = torch.randint(0, 2 * pad + 1, (1,)).item()
        return padded[:, :, dy:dy + H, dx:dx + W]



# Датасет в памяти

class FastTensorDataset(Dataset):

    def __init__(self, images_tensor, labels_tensor):
        self.images = images_tensor
        self.targets = labels_tensor

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.targets[idx]



# Связные блочные маски

class ContiguousBlockMasker:
    """
    - ~25%: блок 4x4 (16 патчей)
    - ~50%: блок 4x8 или 8x4 (32 патча)
    - ~75%: блок 6x8 или 8x6 (48 патчей)
    """

    def __init__(self, grid_size=8, target_ratio=0.5):
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size  # 64
        self.target_ratio = target_ratio

        if target_ratio <= 0.35:
            self.shapes = [(4, 4)]
            self.num_target = 16
        elif target_ratio <= 0.60:
            self.shapes = [(4, 8), (8, 4)]
            self.num_target = 32
        else:
            self.shapes = [(6, 8), (8, 6)]
            self.num_target = 48

        self.num_context = self.num_patches - self.num_target

    def __call__(self, batch_size, device="cpu"):
        """
            context_indices: (B, N_vis) — номера видимых патчей
            target_indices: (B, N_target) — номера скрытых патчей
            actual_ratio: реальный процент скрытой площади.
        """
        h, w = random.choice(self.shapes)
        r = random.randint(0, self.grid_size - h)
        c = random.randint(0, self.grid_size - w)

        grid = torch.zeros(self.grid_size, self.grid_size, dtype=torch.bool, device=device)
        grid[r:r + h, c:c + w] = True
        grid_flat = grid.reshape(-1)

        target_idx_1d = torch.nonzero(grid_flat, as_tuple=False).squeeze(1)
        context_idx_1d = torch.nonzero(~grid_flat, as_tuple=False).squeeze(1)

        context_indices = context_idx_1d.unsqueeze(0).expand(batch_size, -1)
        target_indices = target_idx_1d.unsqueeze(0).expand(batch_size, -1)

        actual_ratio = self.num_target / float(self.num_patches)
        return context_indices, target_indices, actual_ratio


# Загрузка CIFAR-10, нормализация и разбиение на обучение, тест, валидацию

def get_cifar10_datasets(data_dir=DEFAULT_DATA_DIR, split_seed=DEFAULT_SPLIT_SEED):

    tr_img_path = os.path.join(data_dir, "train_images.npy")
    tr_lbl_path = os.path.join(data_dir, "train_labels.npy")
    te_img_path = os.path.join(data_dir, "test_images.npy")
    te_lbl_path = os.path.join(data_dir, "test_labels.npy")

    # Ищем все четыре файла и сразу говорим, каких не хватает.
    missing = [p for p in (tr_img_path, tr_lbl_path, te_img_path, te_lbl_path) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "CIFAR-10 .npy files are missing:\n  " + "\n  ".join(missing) +
            "\nPass a valid --data_dir or set the expected files in place."
        )

    raw_train_images = np.load(tr_img_path)
    raw_train_labels = np.load(tr_lbl_path)
    raw_test_images = np.load(te_img_path)
    raw_test_labels = np.load(te_lbl_path)

    # Переводим в float32 и формат (N, 3, 32, 32), значения в диапазоне [0, 1].
    train_t = torch.from_numpy(raw_train_images).permute(0, 3, 1, 2).float() / 255.0
    test_t = torch.from_numpy(raw_test_images).permute(0, 3, 1, 2).float() / 255.0

    # среднее значение и стандартное отклонение для стандартизации картинок вычисляются только на обучающем наборе, потом переносятся
    mean = torch.tensor(CIFAR10_TRAIN_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_TRAIN_STD).view(1, 3, 1, 1)
    train_norm = (train_t - mean) / std
    test_norm = (test_t - mean) / std

    train_labels_t = torch.from_numpy(raw_train_labels).long()
    test_labels_t = torch.from_numpy(raw_test_labels).long()

    # Стратифицированный сплит 45k / 5k: по 500 примеров каждого класса в val.
    rng = np.random.RandomState(split_seed)
    train_indices = []
    val_indices = []

    for c in range(10):
        cls_idx = np.where(raw_train_labels == c)[0]
        rng.shuffle(cls_idx)
        val_indices.extend(cls_idx[:500].tolist())
        train_indices.extend(cls_idx[500:].tolist())

    train_indices = sorted(train_indices)
    val_indices = sorted(val_indices)

    train_norm_set = FastTensorDataset(train_norm[train_indices], train_labels_t[train_indices])
    val_norm_set = FastTensorDataset(train_norm[val_indices], train_labels_t[val_indices])
    test_norm_set = FastTensorDataset(test_norm, test_labels_t)

    return {
        "train_pretrain": train_norm_set,
        "train_eval": train_norm_set,
        "val": val_norm_set,
        "test": test_norm_set,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "raw_train_labels": raw_train_labels,
    }


def get_dataloaders(
    data_dir=DEFAULT_DATA_DIR,
    batch_size=128,
    num_workers=0,
    split_seed=DEFAULT_SPLIT_SEED,
    seed=42,
):


    # split_seed фиксирует состав val-выборки для равного сравнения моделей,
    # seed задаёт воспроизводимый порядок батчей при обучении.

    ds = get_cifar10_datasets(data_dir=data_dir, split_seed=split_seed)

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(seed)

    train_loader = DataLoader(
        ds["train_pretrain"], batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        generator=shuffle_generator,
    )
    val_loader = DataLoader(
        ds["val"], batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        ds["test"], batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader, ds



# Вложенные подвыборки меток (10 / 50 / 200 примеров на класс)

def generate_nested_subsets(
    targets,
    num_classes=10,
    counts=(10, 50, 200),
    seed=DEFAULT_SUBSET_SEED,
    save_path=None,
):
    """
    Формирует вложенные наборы индексов по принципу матрёшки (10 ⊂ 50 ⊂ 200 примеров
    на каждый класс) из 45k обучающих изображений для честной оценки при дефиците меток.
    """

    rng = np.random.RandomState(seed)
    targets = np.asarray(targets)

    # Для каждого класса запоминаем, где лежат его примеры.
    class_indices = {c: np.where(targets == c)[0] for c in range(num_classes)}

    # Заранее перемешиваем индексы внутри каждого класса.
    shuffled_class_indices = {}
    for c in range(num_classes):
        idx = class_indices[c].copy()
        rng.shuffle(idx)
        shuffled_class_indices[c] = idx

    nested_subsets = {}
    for count in counts:
        subset_indices = []
        for c in range(num_classes):
            subset_indices.extend(shuffled_class_indices[c][:count].tolist())
        nested_subsets[count] = sorted(subset_indices)

    # Проверяем, что подвыборки действительно вложены друг в друга.
    ordered_counts = list(counts)
    for smaller, larger in zip(ordered_counts, ordered_counts[1:]):
        assert set(nested_subsets[smaller]).issubset(set(nested_subsets[larger])), (
            f"Subset {smaller} must be a subset of {larger}"
        )

    if save_path:
        parent = os.path.dirname(os.path.abspath(save_path))
        os.makedirs(parent, exist_ok=True)
        # В JSON ключи обязаны быть строками.
        json_dict = {str(k): v for k, v in nested_subsets.items()}
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(json_dict, f, indent=2)

    return nested_subsets


def load_nested_subsets(load_path):
    with open(load_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


def get_or_create_nested_subsets(
    targets,
    save_path,
    num_classes=10,
    counts=(10, 50, 200),
    seed=DEFAULT_SUBSET_SEED,
):
    # Загружает вложенные подвыборки из ``save_path`` или создаёт и сохраняет их.
    if save_path and os.path.exists(save_path):
        return load_nested_subsets(save_path)
    return generate_nested_subsets(
        targets=targets,
        num_classes=num_classes,
        counts=counts,
        seed=seed,
        save_path=save_path,
    )
