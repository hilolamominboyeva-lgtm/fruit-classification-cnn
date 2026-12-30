"""Datasetni tekshirish va train/validation/test to'plamlarini yaratish."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = ["apple", "banana", "orange"]
IMAGE_SIZE = 128


def build_loaders(data_dir: str | Path, batch_size: int = 32, seed: int = 42):
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset papkasi topilmadi: {root}")

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    probe = datasets.ImageFolder(root)
    if probe.classes != CLASSES:
        raise ValueError(
            f"Klass papkalari {CLASSES} tartibida bo'lishi kerak. Topildi: {probe.classes}. "
            "Papka nomlarini kichik harfda aynan apple, banana, orange deb yozing."
        )
    class_indices = {name: [] for name in CLASSES}
    for index, target in enumerate(probe.targets):
        class_indices[probe.classes[target]].append(index)
    low_count = {name: len(indices) for name, indices in class_indices.items() if len(indices) < 3}
    if low_count:
        raise ValueError(f"Har bir sinfda train/validation/test uchun kamida 3 ta rasm kerak. Topildi: {low_count}")

    # Har bir sinfdan alohida bo'lish klassning test yoki validation'da yo'qolishiga yo'l qo'ymaydi.
    rng = torch.Generator().manual_seed(seed)
    train_indices, val_indices, test_indices = [], [], []
    for indices in class_indices.values():
        order = torch.randperm(len(indices), generator=rng).tolist()
        shuffled = [indices[i] for i in order]
        n_test = max(1, round(len(shuffled) * 0.15))
        n_val = max(1, round(len(shuffled) * 0.15))
        test_indices.extend(shuffled[:n_test])
        val_indices.extend(shuffled[n_test:n_test + n_val])
        train_indices.extend(shuffled[n_test + n_val:])

    # Har splitga o'z transformini qo'llash uchun bir xil indeksli ImageFolder nusxalar.
    train_data = datasets.ImageFolder(root, transform=train_transform)
    eval_data = datasets.ImageFolder(root, transform=eval_transform)
    train_subset = Subset(train_data, train_indices)
    val_subset = Subset(eval_data, val_indices)
    test_subset = Subset(eval_data, test_indices)
    return (
        DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=0),
        probe.classes,
    )
