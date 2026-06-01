"""
Обучение реставратора (PConvUNet) — второй сети пайплайна.

Что делает скрипт:
    1. Загружает подготовленный датасет в режиме "restorer":
       тройки (corrupted, defect_mask, clean).
    2. Преобразует вход под реставратор:
       - defect_mask (1=дефект) -> validity_mask (1=цел)
       - в corrupted дырки обнуляются
    3. Обучает PConvUNet минимизацией составной потери (losses.InpaintingLoss).
    4. Считает на валидации метрики качества восстановления: PSNR, SSIM.
    5. Сохраняет лучший чекпоинт (по PSNR) и историю в CSV.

Метрики:
    PSNR — пиковое отношение сигнал/шум, дБ. Чем выше, тем точнее пиксели.
    SSIM — индекс структурного сходства, [0..1]. Ближе к 1 — лучше.
    Каждая метрика считается в ДВУХ вариантах:
      - по всему изображению (композиту) — то, что увидит пользователь;
      - только в зоне дефектов ("в дырках") — честная оценка качества
        восстановления, не "размытая" огромной долей неизменённого фона.

Запуск:
    python train_restorer.py --dataset_dir ./dataset \\
        --output_dir ./runs/restorer --epochs 30 --batch_size 8
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import DefectDataset
from partialconv_inpainter import build_restorer
from losses import InpaintingLoss


# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Фиксирует все генераторы случайных чисел."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Подготовка входа реставратора
# ---------------------------------------------------------------------------
def make_restorer_input(
    corrupted: torch.Tensor, defect_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Преобразует выход датасета под вход реставратора.

    Args:
        corrupted:    (B,3,H,W) — повреждённое изображение
        defect_mask:  (B,1,H,W) — маска ДЕФЕКТОВ (1 = дефект, 0 = цел)
    Returns:
        masked_image:  (B,3,H,W) — изображение с обнулёнными дырами
        validity_mask: (B,1,H,W) — маска ВАЛИДНОСТИ (1 = цел, 0 = дыра)
    """
    # Инверсия: дефект -> дыра
    validity_mask = 1.0 - defect_mask
    # В дырах обнуляем пиксели — PConv не должен видеть повреждённое содержимое
    masked_image = corrupted * validity_mask
    return masked_image, validity_mask


# ---------------------------------------------------------------------------
# Метрики качества восстановления
# ---------------------------------------------------------------------------
def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    PSNR между двумя изображениями в [0,1]. Возвращает дБ.
    Считается на батче целиком (по всем пикселям).
    """
    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return 99.0  # изображения идентичны
    return float(10.0 * torch.log10(1.0 / mse))


def _ssim_map(pred: torch.Tensor, target: torch.Tensor,
              window_size: int = 11) -> torch.Tensor:
    """
    Возвращает ПОПИКСЕЛЬНУЮ карту SSIM формы (B, C, H, W).

    Вынесено в отдельную функцию, чтобы одну и ту же карту можно было
    усреднить либо по всему изображению (обычный SSIM), либо только
    по зоне дефектов (SSIM в дырках).
    """
    import torch.nn.functional as F

    # Гауссово окно
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum()).to(pred.device)
    window = g[:, None] @ g[None, :]
    window = window.expand(pred.shape[1], 1, window_size, window_size)

    pad = window_size // 2
    mu1 = F.conv2d(pred, window, padding=pad, groups=pred.shape[1])
    mu2 = F.conv2d(target, window, padding=pad, groups=pred.shape[1])

    mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad,
                         groups=pred.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad,
                         groups=pred.shape[1]) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad,
                       groups=pred.shape[1]) - mu1_mu2

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = (((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) /
                ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)))
    return ssim_map


def ssim(pred: torch.Tensor, target: torch.Tensor,
         window_size: int = 11) -> float:
    """
    SSIM (структурное сходство) между двумя изображениями в [0,1].
    Усреднение по всему изображению, каналам и батчу.

    Упрощённая реализация: гауссово окно. Для дипломной работы такой
    реализации достаточно; при желании можно заменить на библиотечную
    (например, из torchmetrics).
    """
    return float(_ssim_map(pred, target, window_size).mean())


# ---------------------------------------------------------------------------
# Метрики только в зоне дефектов ("в дырках")
# ---------------------------------------------------------------------------
# Метрики по всему изображению (выше) завышены и слабо чувствительны:
# дефекты занимают малую долю пикселей, а 90%+ кадра не тронуты, поэтому
# PSNR/SSIM по всему кадру в основном отражают неизменённый фон.
# Метрики в дырках оценивают именно то, что восстановила сеть, и потому
# честнее характеризуют качество реставрации.

def psnr_in_holes(pred: torch.Tensor, target: torch.Tensor,
                  hole: torch.Tensor) -> tuple[float, float]:
    """
    Накопители для PSNR в дырках.

    Args:
        pred, target: (B,3,H,W) в [0,1]
        hole:         (B,1,H,W), 1 = дефект (дыра), 0 = цел
    Returns:
        (sum_squared_error_in_holes, n_hole_pixel_channels)
        Возвращаем суммы, а не готовый PSNR: усреднять PSNR по батчам
        некорректно, поэтому квадрат ошибки копится по всей валидации,
        а PSNR считается один раз в конце.
    """
    hole_c = hole.expand_as(pred)
    se = float((((pred - target) ** 2) * hole_c).sum())
    px = float(hole_c.sum())
    return se, px


def ssim_in_holes(pred: torch.Tensor, target: torch.Tensor,
                  hole: torch.Tensor, window_size: int = 11) -> tuple[float, float]:
    """
    Накопители для SSIM в дырках: усредняем карту SSIM только по пикселям
    дефектов. Возвращает (sum_ssim_in_holes, n_hole_pixel_channels).
    """
    smap = _ssim_map(pred, target, window_size)
    hole_c = hole.expand_as(smap)
    s = float((smap * hole_c).sum())
    px = float(hole_c.sum())
    return s, px


# ---------------------------------------------------------------------------
# Эпоха обучения / валидация
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    """Одна эпоха обучения. Возвращает средний total loss."""
    model.train()
    total = 0.0
    for corrupted, defect_mask, clean in loader:
        corrupted = corrupted.to(device)
        defect_mask = defect_mask.to(device)
        clean = clean.to(device)

        masked, validity = make_restorer_input(corrupted, defect_mask)

        optimizer.zero_grad()
        pred = model(masked, validity)
        loss, _ = criterion(pred, clean, validity)
        loss.backward()
        optimizer.step()

        total += loss.item() * corrupted.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Прогон по валидации. Возвращает (средний loss, метрики)."""
    model.eval()
    total_loss = 0.0
    # Метрики по всему кадру (как раньше): усредняем по батчам, вес = размер батча
    psnr_sum, ssim_sum, n = 0.0, 0.0, 0
    # Метрики в дырках: копим суммы по ВСЕМ пикселям дефектов за всю валидацию
    hole_se, hole_px = 0.0, 0.0          # для PSNR в дырках
    hole_ssim_sum, hole_ssim_px = 0.0, 0.0  # для SSIM в дырках

    for corrupted, defect_mask, clean in loader:
        corrupted = corrupted.to(device)
        defect_mask = defect_mask.to(device)
        clean = clean.to(device)

        masked, validity = make_restorer_input(corrupted, defect_mask)
        pred = model(masked, validity)
        loss, _ = criterion(pred, clean, validity)
        total_loss += loss.item() * corrupted.size(0)

        # Композит: вне дыр оригинал, в дырах предсказание
        comp = validity * clean + (1 - validity) * pred
        comp = comp.clamp(0, 1)

        # --- метрики по всему изображению ---
        bs = corrupted.size(0)
        psnr_sum += psnr(comp, clean) * bs
        ssim_sum += ssim(comp, clean) * bs
        n += bs

        # --- метрики только в зоне дефектов ---
        hole = 1.0 - validity   # (B,1,H,W), 1 = дефект
        se, px = psnr_in_holes(comp, clean, hole)
        hole_se += se
        hole_px += px
        s, spx = ssim_in_holes(comp, clean, hole)
        hole_ssim_sum += s
        hole_ssim_px += spx

    # PSNR в дырках: один раз из накопленной квадратичной ошибки
    if hole_px > 0:
        mse_hole = hole_se / hole_px
        psnr_hole = 99.0 if mse_hole == 0 else float(10.0 * np.log10(1.0 / mse_hole))
        ssim_hole = hole_ssim_sum / hole_ssim_px
    else:
        # На валидации без единого дефекта (крайне маловероятно)
        psnr_hole, ssim_hole = 99.0, 1.0

    metrics = {
        "psnr": psnr_sum / n,
        "ssim": ssim_sum / n,
        "psnr_hole": psnr_hole,
        "ssim_hole": ssim_hole,
    }
    return total_loss / len(loader.dataset), metrics


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Обучение реставратора")
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path,
                        default=Path("./runs/restorer"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Реставратор тяжелее детектора; при нехватке "
                             "памяти GPU уменьшите до 4")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")

    # --- Данные (режим restorer: corrupted, defect_mask, clean) ---
    train_ds = DefectDataset(args.dataset_dir, split="train",
                             mode="restorer", augment=True)
    val_ds = DefectDataset(args.dataset_dir, split="val",
                           mode="restorer", augment=False)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)

    # --- Модель, потеря, оптимизатор ---
    model = build_restorer().to(device)
    criterion = InpaintingLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "history.csv"
    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss",
             "val_psnr", "val_ssim",
             "val_psnr_hole", "val_ssim_hole", "lr"]
        )

    print(f"\nНачинаем обучение реставратора: {args.epochs} эпох\n")
    best_psnr = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion,
                                     optimizer, device)
        val_loss, metrics = validate(model, val_loader, criterion, device)
        scheduler.step(metrics["psnr"])
        dt = time.time() - t0

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Эпоха {epoch:3d}/{args.epochs} | "
              f"train {train_loss:.4f} | val {val_loss:.4f} | "
              f"PSNR {metrics['psnr']:.2f} / дырки {metrics['psnr_hole']:.2f} | "
              f"SSIM {metrics['ssim']:.4f} / дырки {metrics['ssim_hole']:.4f} | "
              f"{dt:.1f}s")

        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                f"{metrics['psnr']:.4f}", f"{metrics['ssim']:.4f}",
                f"{metrics['psnr_hole']:.4f}", f"{metrics['ssim_hole']:.4f}",
                f"{lr_now:.2e}",
            ])

        # Сохраняем лучший чекпоинт по PSNR (по всему кадру — как раньше,
        # чтобы не менять динамику отбора; метрики в дырках тоже пишем).
        if metrics["psnr"] > best_psnr:
            best_psnr = metrics["psnr"]
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_psnr": best_psnr,
                "val_ssim": metrics["ssim"],
                "val_psnr_hole": metrics["psnr_hole"],
                "val_ssim_hole": metrics["ssim_hole"],
                "args": vars(args),
            }, args.output_dir / "best_restorer.pt")
            print(f"         -> новый лучший чекпоинт (PSNR {best_psnr:.2f}, "
                  f"в дырках {metrics['psnr_hole']:.2f})")

    print(f"\nОбучение завершено. Лучший val PSNR: {best_psnr:.2f}")
    print(f"Чекпоинт: {args.output_dir / 'best_restorer.pt'}")
    print(f"История:  {history_path}")


if __name__ == "__main__":
    main()
