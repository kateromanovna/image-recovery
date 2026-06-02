"""
Составная функция потерь для обучения реставратора (Liu et al., 2018).

Полная потеря складывается из слагаемых:

    L_valid       — L1-ошибка ВНЕ дыр (не портить целые пиксели)
    L_hole        — L1-ошибка ВНУТРИ дыр (восстановить повреждённое)
    L_perceptual  — разница «глубоких признаков» VGG (визуальное сходство)
    L_style       — разница матриц Грама признаков VGG (текстура/стиль)
    L_tv          — total variation на стыке дыры (гладкость границ)
    L_gradient    — L1 между градиентами композита и эталона: требует
                    совпадения краёв/текстуры, борется с замыливанием
                    крупных дыр (пятен), которое даёт L1-усреднение

Итог:
    L = w_valid·L_valid + w_hole·L_hole + w_perc·L_perceptual
        + w_style·L_style + w_tv·L_tv + w_grad·L_gradient

Базовые веса взяты из статьи Liu et al., но скорректированы под наш
сценарий: TV снижен (0.1 -> 0.01) и perceptual повышен (0.05 -> 0.1),
добавлен градиентный член — всё ради резкости восстановленных пятен.
Perceptual и style считаются и для предсказания, и для «композита»
(предсказание в дырах + оригинал вне дыр) — как в оригинале.

Соглашение о маске здесь: mask = 1 — ВАЛИДНЫЙ пиксель, 0 — дыра
(то же, что в partialconv_inpainter.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import VGG16_Weights


class VGGFeatures(nn.Module):
    """
    Экстрактор признаков на основе предобученного VGG-16.

    Возвращает карты активаций после слоёв relu1_2, relu2_2, relu3_3 —
    это стандартный выбор для perceptual loss. Веса VGG заморожены.

    Вход ожидается в диапазоне [0, 1], RGB. Внутри применяется
    нормализация ImageNet (VGG обучался на так нормированных данных).
    """

    # Индексы слоёв в vgg16.features, ПОСЛЕ которых снимаем активации
    LAYER_IDS = (3, 8, 15)  # relu1_2, relu2_2, relu3_3

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.features = vgg.features[:max(self.LAYER_IDS) + 1].eval()
        for p in self.features.parameters():
            p.requires_grad = False

        # Константы нормализации ImageNet
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """x: (B,3,H,W) в [0,1]. Возвращает список карт признаков."""
        x = (x - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.LAYER_IDS:
                feats.append(x)
        return feats


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    """
    Матрица Грама карты признаков — описывает корреляции каналов,
    то есть «стиль»/текстуру независимо от расположения.
    feat: (B, C, H, W) -> (B, C, C)
    """
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w)
    gram = torch.bmm(f, f.transpose(1, 2))
    # Нормируем на число элементов, иначе значение зависит от размера
    return gram / (c * h * w)


def total_variation_loss(x: torch.Tensor) -> torch.Tensor:
    """
    Total variation — сумма модулей разностей соседних пикселей.
    Штрафует резкие перепады, делая результат глаже.
    """
    tv_h = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    tv_w = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return tv_h + tv_w


def gradient_matching_loss(pred: torch.Tensor,
                           target: torch.Tensor) -> torch.Tensor:
    """
    L1 между ГРАДИЕНТАМИ изображений (конечные разности по x и y).

    В отличие от TV (которая просто штрафует любые перепады и потому
    сглаживает), этот член требует, чтобы перепады в восстановлении
    СОВПАДАЛИ с перепадами эталона. Тем самым он награждает наличие тех
    же краёв и текстуры, что и в оригинале, и противодействует
    «переусреднению» L1-потери — главной причине замыливания крупных дыр.
    """
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    tgt_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    tgt_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return (pred_dx - tgt_dx).abs().mean() + (pred_dy - tgt_dy).abs().mean()


class InpaintingLoss(nn.Module):
    """
    Полная составная функция потерь реставратора.

    Веса по умолчанию — из статьи Liu et al. (2018).
    """

    def __init__(
            self,
            w_valid: float = 1.0,
            w_hole: float = 6.0,
            w_perceptual: float = 0.1,    # было 0.05 — усиливаем толчок к текстуре
            w_style: float = 120.0,
            w_tv: float = 0.01,           # было 0.1 — снимаем основной приказ "сглаживай"
            w_gradient: float = 0.5,      # новый член: совпадение краёв против мыла
    ):
        super().__init__()
        self.vgg = VGGFeatures()
        self.w_valid = w_valid
        self.w_hole = w_hole
        self.w_perceptual = w_perceptual
        self.w_style = w_style
        self.w_tv = w_tv
        self.w_gradient = w_gradient
        self.l1 = nn.L1Loss()

    def forward(
            self,
            pred: torch.Tensor,    # (B,3,H,W) — выход сети
            target: torch.Tensor,  # (B,3,H,W) — эталон (чистое изображение)
            mask: torch.Tensor,    # (B,1,H,W) — маска валидности (1=цел, 0=дыра)
    ) -> tuple[torch.Tensor, dict]:
        """
        Возвращает (полная потеря, словарь со значениями слагаемых).
        Словарь — для логирования, чтобы видеть вклад каждого члена.
        """
        # Композит: вне дыр берём оригинал, в дырах — предсказание сети.
        # Так оценивается то, что реально увидит пользователь.
        comp = mask * target + (1 - mask) * pred

        # --- Пиксельные L1-потери ---
        # valid — вне дыр (mask=1), hole — в дырах (mask=0)
        loss_valid = self.l1(mask * pred, mask * target)
        loss_hole = self.l1((1 - mask) * pred, (1 - mask) * target)

        # --- Признаки VGG для pred, comp и target ---
        feat_pred = self.vgg(pred)
        feat_comp = self.vgg(comp)
        feat_target = self.vgg(target)

        # --- Perceptual loss: L1 по картам признаков ---
        loss_perc = 0.0
        for fp, fc, ft in zip(feat_pred, feat_comp, feat_target):
            loss_perc = loss_perc + self.l1(fp, ft) + self.l1(fc, ft)

        # --- Style loss: L1 по матрицам Грама ---
        loss_style = 0.0
        for fp, fc, ft in zip(feat_pred, feat_comp, feat_target):
            gt = gram_matrix(ft)
            loss_style = loss_style + self.l1(gram_matrix(fp), gt)
            loss_style = loss_style + self.l1(gram_matrix(fc), gt)

        # --- Total variation на композите ---
        loss_tv = total_variation_loss(comp)

        # --- Градиентная потеря: совпадение краёв композита и эталона ---
        # Считается на композите (то, что увидит пользователь). Толкает
        # сеть воспроизводить настоящие перепады/текстуру вместо мыла.
        loss_grad = gradient_matching_loss(comp, target)

        # --- Суммарная потеря ---
        total = (
                self.w_valid * loss_valid
                + self.w_hole * loss_hole
                + self.w_perceptual * loss_perc
                + self.w_style * loss_style
                + self.w_tv * loss_tv
                + self.w_gradient * loss_grad
        )

        # На случай, если слагаемое осталось скаляром (пустой список фич) —
        # приводим к тензору, чтобы .detach() не упал
        def _val(v):
            return float(v.detach()) if torch.is_tensor(v) else float(v)

        parts = {
            "valid": _val(loss_valid),
            "hole": _val(loss_hole),
            "perceptual": _val(loss_perc),
            "style": _val(loss_style),
            "tv": _val(loss_tv),
            "gradient": _val(loss_grad),
            "total": _val(total),
        }
        return total, parts


# Проверка модуля
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")

    criterion = InpaintingLoss().to(device)

    pred = torch.rand(2, 3, 256, 256, device=device, requires_grad=True)
    target = torch.rand(2, 3, 256, 256, device=device)
    mask = (torch.rand(2, 1, 256, 256, device=device) > 0.3).float()

    loss, parts = criterion(pred, target, mask)
    print("Слагаемые потери:")
    for k, v in parts.items():
        print(f"  {k:12s}: {v:.5f}")

    # Проверяем, что градиент течёт
    loss.backward()
    assert pred.grad is not None and pred.grad.abs().sum() > 0
    print("Градиент через функцию потерь течёт — ОК")