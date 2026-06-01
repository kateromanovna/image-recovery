"""
Обучение детектора дефектов.

Что делает скрипт:
    1. Читает подготовленный датасет (выход prepare_dataset.py).
    2. Создаёт PyTorch Dataset/DataLoader для train и val.
    3. Обучает U-Net-детектор с функцией потерь Dice + BCE.
    4. На каждой эпохе считает метрики на val: IoU, F1, Precision, Recall.
    5. Сохраняет лучший по val IoU чекпоинт.
    6. Пишет историю обучения в CSV (для графиков в дипломе).

Почему функция потерь = Dice + BCE:
    Задача сильно несбалансирована: дефекты занимают ~1-4% пикселей.
    - Чистый BCE при таком дисбалансе склонен предсказывать "всё чисто"
      (это уже даёт ~97% попиксельной точности, но IoU = 0).
    - Dice loss напрямую оптимизирует перекрытие масок и устойчив
      к дисбалансу классов.
    - BCE добавляется как стабилизирующее слагаемое: даёт гладкий
      градиент на ранних эпохах, когда Dice ещё близок к вырожденному.
    Сумма Dice + BCE — стандартный и проверенный выбор для бинарной
    сегментации с редким положительным классом.

Воспроизводимость:
    Все источники случайности (инициализация весов, перемешивание
    данных, аугментации) фиксируются seed'ом — как у Сопегина,
    "зафиксирована инициализация генератора псевдослучайных чисел...
    что обеспечило воспроизводимость вычислительного эксперимента".

Использование (локально или в Colab):
    python train_detector.py \
        --dataset_dir ./dataset \
        --variant smp \
        --epochs 30 \
        --batch_size 16 \
        --lr 1e-3 \
        --output_dir ./runs/detector
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from unet_detector import build_detector


# ============================================================================
# Воспроизводимость
# ============================================================================
def set_seed(seed: int) -> None:
    """Фиксирует все источники случайности."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Детерминированный режим cuDNN (чуть медленнее, но воспроизводимо)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Dataset
# ============================================================================
class DefectDataset(Dataset):
    """
    Читает тройки (corrupted, mask) для обучения детектора.

    Детектору нужны только corrupted (вход) и mask (цель).
    clean не используется — он понадобится только реставратору.

    Аугментации (только для train): случайные горизонтальный и
    вертикальный отражения. Аугментации применяются СИНХРОННО к
    изображению и маске, иначе маска перестанет соответствовать дефектам.
    Более агрессивные аугментации (повороты, цветовые сдвиги) намеренно
    не используются: они могут исказить статистику дефектов (например,
    поворот сделает все царапины диагональными).
    """

    def __init__(self, dataset_dir: Path, split: str, augment: bool = False):
        self.dataset_dir = Path(dataset_dir)
        self.corrupted_dir = self.dataset_dir / "corrupted"
        self.mask_dir = self.dataset_dir / "mask"
        self.augment = augment

        # Читаем манифест, отбираем нужный split
        self.ids = []
        with open(self.dataset_dir / "manifest.csv") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] == split:
                    self.ids.append(row["id"])

        if not self.ids:
            raise ValueError(f"В манифесте нет примеров со split='{split}'")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        id_str = self.ids[idx]

        # Загрузка. Изображение -> [0,1], маска -> {0,1}
        corrupted = Image.open(self.corrupted_dir / f"{id_str}.png").convert("RGB")
        mask = Image.open(self.mask_dir / f"{id_str}.png").convert("L")

        corrupted = np.asarray(corrupted, dtype=np.float32) / 255.0  # (H,W,3)
        mask = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)  # (H,W)

        # Синхронные аугментации
        if self.augment:
            if random.random() < 0.5:  # горизонтальное отражение
                corrupted = corrupted[:, ::-1, :].copy()
                mask = mask[:, ::-1].copy()
            if random.random() < 0.5:  # вертикальное отражение
                corrupted = corrupted[::-1, :, :].copy()
                mask = mask[::-1, :].copy()

        # В тензоры: (3,H,W) и (1,H,W)
        corrupted = torch.from_numpy(corrupted).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0)
        return corrupted, mask


# ============================================================================
# Функция потерь
# ============================================================================
def dice_loss(logits: torch.Tensor, target: torch.Tensor,
              eps: float = 1e-6) -> torch.Tensor:
    """
    Dice loss = 1 - Dice coefficient.

    Dice = 2|X∩Y| / (|X| + |Y|). Считаем на вероятностях (после сигмоиды),
    что делает его дифференцируемым. Усредняем по батчу.
    """
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)        # (B, H*W)
    target = target.flatten(1)      # (B, H*W)

    intersection = (probs * target).sum(dim=1)
    union = probs.sum(dim=1) + target.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    """
    Комбинированная функция потерь: Dice + BCE.

    Параметр pos_weight передаётся в BCE и задаёт вес положительного
    класса (пиксели-дефекты). При pos_weight > 1 сеть сильнее штрафуется
    за ПРОПУСК дефекта (ложноотрицательные предсказания), чем за ложное
    срабатывание. Это смещает баланс в сторону полноты (recall) и помогает
    находить малозаметные дефекты — например, низкоконтрастные пятна,
    которые сеть с pos_weight=1 склонна пропускать.
    """

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0,
                 pos_weight: float = 1.0):
        super().__init__()
        # pos_weight в BCEWithLogitsLoss ожидается тензором
        pw = torch.tensor([pos_weight]) if pos_weight != 1.0 else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (self.bce_weight * self.bce(logits, target)
                + self.dice_weight * dice_loss(logits, target))


# ============================================================================
# Метрики
# ============================================================================
@torch.no_grad()
def compute_metrics(logits: torch.Tensor, target: torch.Tensor,
                    threshold: float = 0.5) -> dict[str, float]:
    """
    Считает метрики бинарной сегментации на одном батче.

    Возвращает суммы TP/FP/FN и количество пикселей — чтобы потом
    корректно усреднить по всему val (нельзя усреднять IoU по батчам:
    среднее IoU != IoU от суммарных TP/FP/FN).
    """
    probs = torch.sigmoid(logits)
    pred = (probs > threshold).float()

    tp = (pred * target).sum().item()
    fp = (pred * (1 - target)).sum().item()
    fn = ((1 - pred) * target).sum().item()
    tn = ((1 - pred) * (1 - target)).sum().item()
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def aggregate_metrics(totals: dict[str, float]) -> dict[str, float]:
    """Из суммарных TP/FP/FN/TN считает финальные метрики."""
    tp, fp, fn, tn = totals["tp"], totals["fp"], totals["fn"], totals["tn"]
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)
    return {
        "iou": iou, "f1": f1, "precision": precision,
        "recall": recall, "accuracy": accuracy,
    }


# ============================================================================
# Цикл обучения
# ============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    """Одна эпоха обучения. Возвращает средний loss."""
    model.train()
    total_loss = 0.0
    for corrupted, mask in loader:
        corrupted = corrupted.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()
        logits = model(corrupted)
        loss = criterion(logits, mask)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * corrupted.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device) -> tuple[float, dict]:
    """Прогон по val. Возвращает (средний loss, словарь метрик)."""
    model.eval()
    total_loss = 0.0
    totals = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}
    for corrupted, mask in loader:
        corrupted = corrupted.to(device)
        mask = mask.to(device)

        logits = model(corrupted)
        loss = criterion(logits, mask)
        total_loss += loss.item() * corrupted.size(0)

        batch_m = compute_metrics(logits, mask)
        for k in totals:
            totals[k] += batch_m[k]

    avg_loss = total_loss / len(loader.dataset)
    metrics = aggregate_metrics(totals)
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser(description="Обучение детектора дефектов")
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("./runs/detector"))
    parser.add_argument("--variant", choices=["smp", "scratch"], default="smp",
                        help="smp = U-Net+ResNet34 (предобуч.); scratch = ручная реализация")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos_weight", type=float, default=3.0,
                        help="Вес класса дефектов в BCE. >1 усиливает поиск "
                             "малозаметных дефектов (recall) ценой роста "
                             "ложных срабатываний. 1.0 = без взвешивания. "
                             "3.0 подобрано для уверенного поиска пятен.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    # --- Данные ---
    train_ds = DefectDataset(args.dataset_dir, "train", augment=True)
    val_ds = DefectDataset(args.dataset_dir, "val", augment=False)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # --- Модель, лосс, оптимизатор ---
    encoder_weights = "imagenet" if args.variant == "smp" else None
    if args.variant == "smp":
        model = build_detector("smp", encoder_weights=encoder_weights)
    else:
        model = build_detector("scratch")
    model = model.to(device)

    criterion = DiceBCELoss(
        bce_weight=1.0, dice_weight=1.0, pos_weight=args.pos_weight,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Снижаем lr, когда val IoU перестаёт расти
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    # --- История обучения ---
    history_path = args.output_dir / "history.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_iou",
                         "val_f1", "val_precision", "val_recall", "lr"])

    best_iou = -1.0
    print(f"\nНачинаем обучение: {args.epochs} эпох, вариант '{args.variant}'\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion,
                                     optimizer, device)
        val_loss, metrics = validate(model, val_loader, criterion, device)
        scheduler.step(metrics["iou"])
        cur_lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        print(f"Эпоха {epoch:3d}/{args.epochs} | "
              f"train {train_loss:.4f} | val {val_loss:.4f} | "
              f"IoU {metrics['iou']:.4f} | F1 {metrics['f1']:.4f} | "
              f"P {metrics['precision']:.3f} R {metrics['recall']:.3f} | "
              f"{dt:.1f}s")

        # Запись в историю
        with open(history_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                             f"{metrics['iou']:.6f}", f"{metrics['f1']:.6f}",
                             f"{metrics['precision']:.6f}",
                             f"{metrics['recall']:.6f}", f"{cur_lr:.2e}"])

        # Сохраняем лучший чекпоинт по val IoU
        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "variant": args.variant,
                "val_iou": best_iou,
                "args": vars(args),
            }, args.output_dir / "best_detector.pt")
            print(f"         -> новый лучший чекпоинт (IoU {best_iou:.4f})")

    print(f"\nОбучение завершено. Лучший val IoU: {best_iou:.4f}")
    print(f"Чекпоинт: {args.output_dir / 'best_detector.pt'}")
    print(f"История:  {history_path}")


if __name__ == "__main__":
    main()
