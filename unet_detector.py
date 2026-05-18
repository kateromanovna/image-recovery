"""
Архитектура детектора дефектов: U-Net с ResNet-энкодером.

Задача детектора — СЕГМЕНТАЦИЯ: на вход RGB-изображение (3, H, W),
на выход одноканальная маска (1, H, W) с вероятностью "пиксель повреждён".

Почему U-Net с ResNet-энкодером, а не "чистый ResNet":
    Чистый ResNet — классификатор: изображение -> один вектор меток.
    Он не умеет выдавать карту той же размерности, что вход.
    Для попиксельной разметки нужна encoder-decoder архитектура.
    U-Net (Ronneberger et al., 2015) — стандарт для сегментации:
      - энкодер (сжимающий путь) извлекает признаки разных масштабов;
      - декодер (расширяющий путь) восстанавливает разрешение;
      - skip-связи передают точную пространственную информацию
        с уровней энкодера на соответствующие уровни декодера.
    В роли энкодера используется ResNet-34 — отсюда и формулировка
    "ResNet для детекции". Такой выбор согласуется с Renaudeau et al.
    (2021), где U-Net применялась для детекции дефектов на кадрах
    старых фильмов.

В файле два варианта:
    1. build_smp_unet()   — U-Net + ResNet-34 из библиотеки
       segmentation_models_pytorch, с энкодером, предобученным на
       ImageNet. Основной рабочий вариант: быстро, надёжно,
       предобученные веса ускоряют сходимость.
    2. UNetResNetScratch  — U-Net с ResNet-подобным энкодером,
       реализованный вручную "с нуля". Нужен для диплома, чтобы
       показать понимание архитектуры, а не только вызов библиотеки.

Оба варианта взаимозаменяемы: принимают (B,3,H,W), возвращают (B,1,H,W)
с логитами (без сигмоиды — сигмоида применяется в функции потерь).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Вариант 1. U-Net + ResNet-34 из segmentation_models_pytorch
# ============================================================================
def build_smp_unet(
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
) -> nn.Module:
    """
    Собирает U-Net с ResNet-энкодером через segmentation_models_pytorch.

    Args:
        encoder_name: какой бэкбон ('resnet34' по умолчанию — баланс
                      качества и скорости для Colab).
        encoder_weights: 'imagenet' -> предобученный энкодер;
                         None -> обучение с нуля.

    Returns:
        nn.Module: принимает (B, 3, H, W), возвращает (B, 1, H, W) логиты.
    """
    import segmentation_models_pytorch as smp

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,            # один класс: дефект / не дефект
        activation=None,      # без активации -> логиты на выходе
    )
    return model


# ============================================================================
# Вариант 2. U-Net с ResNet-подобным энкодером "с нуля"
# ============================================================================
class ResidualBlock(nn.Module):
    """
    Базовый остаточный блок ResNet (как в ResNet-18/34).

    Идея остаточной связи (He et al., 2016): вместо того чтобы слой
    учил отображение H(x), он учит остаток F(x) = H(x) - x, а выход
    собирается как F(x) + x. Это решает проблему затухающих градиентов
    в глубоких сетях и позволяет обучать сети из десятков слоёв.

    Блок: Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> (+skip) -> ReLU.
    Если меняется число каналов или разрешение (stride=2), skip-связь
    проходит через свёртку 1x1, чтобы размерности совпали.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # Проекция skip-связи, если размерности не совпадают
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity          # остаточная связь
        return F.relu(out)


class DecoderBlock(nn.Module):
    """
    Блок декодера U-Net: апсемплинг + конкатенация skip + свёртки.

    Шаги:
      1. Увеличиваем разрешение в 2 раза (билинейный апсемплинг).
      2. Конкатенируем с признаками соответствующего уровня энкодера
         (это и есть skip-связь U-Net — она возвращает точную
         пространственную информацию, потерянную при сжатии).
      3. Два свёрточных слоя сглаживают объединённые признаки.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch + skip_ch, out_ch,
                               kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch,
                               kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear",
                          align_corners=False)
        if skip is not None:
            # Подстраховка: если размеры на 1px разошлись из-за нечётностей
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:],
                                  mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class UNetResNetScratch(nn.Module):
    """
    U-Net с ResNet-34-подобным энкодером, реализованная вручную.

    Энкодер повторяет схему ResNet-34:
        stem:    Conv7x7(stride2) -> BN -> ReLU            -> 1/2
        maxpool: MaxPool3x3(stride2)                       -> 1/4
        layer1:  3 x ResidualBlock(64)                     -> 1/4
        layer2:  4 x ResidualBlock(128, первый stride2)    -> 1/8
        layer3:  6 x ResidualBlock(256, первый stride2)    -> 1/16
        layer4:  3 x ResidualBlock(512, первый stride2)    -> 1/32

    Декодер симметрично поднимает разрешение обратно до 1/1, на каждом
    уровне используя skip-связь с соответствующего уровня энкодера.

    Вход:  (B, 3, H, W)
    Выход: (B, 1, H, W) — логиты маски дефектов.
    """

    # число блоков на каждом уровне — конфигурация ResNet-34
    LAYERS = (3, 4, 6, 3)

    def __init__(self):
        super().__init__()

        # --- Энкодер ---
        # stem: уменьшает разрешение в 2 раза, выходные каналы 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64,  64,  self.LAYERS[0], stride=1)
        self.layer2 = self._make_layer(64,  128, self.LAYERS[1], stride=2)
        self.layer3 = self._make_layer(128, 256, self.LAYERS[2], stride=2)
        self.layer4 = self._make_layer(256, 512, self.LAYERS[3], stride=2)

        # --- Декодер ---
        # На каждом уровне: вход (с предыдущего уровня декодера),
        # skip (с энкодера), выход.
        self.dec4 = DecoderBlock(in_ch=512, skip_ch=256, out_ch=256)  # 1/32 -> 1/16
        self.dec3 = DecoderBlock(in_ch=256, skip_ch=128, out_ch=128)  # 1/16 -> 1/8
        self.dec2 = DecoderBlock(in_ch=128, skip_ch=64,  out_ch=64)   # 1/8  -> 1/4
        self.dec1 = DecoderBlock(in_ch=64,  skip_ch=64,  out_ch=64)   # 1/4  -> 1/2
        self.dec0 = DecoderBlock(in_ch=64,  skip_ch=0,   out_ch=32)   # 1/2  -> 1/1

        # Финальная свёртка 1x1: 32 канала -> 1 логит на пиксель
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def _make_layer(self, in_ch: int, out_ch: int,
                    n_blocks: int, stride: int) -> nn.Sequential:
        """Собирает один уровень энкодера из n остаточных блоков."""
        blocks = [ResidualBlock(in_ch, out_ch, stride=stride)]
        for _ in range(n_blocks - 1):
            blocks.append(ResidualBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # --- Энкодер, сохраняем признаки для skip-связей ---
        s0 = self.stem(x)         # (B, 64,  H/2,  W/2)
        p = self.maxpool(s0)      # (B, 64,  H/4,  W/4)
        s1 = self.layer1(p)       # (B, 64,  H/4,  W/4)
        s2 = self.layer2(s1)      # (B, 128, H/8,  W/8)
        s3 = self.layer3(s2)      # (B, 256, H/16, W/16)
        s4 = self.layer4(s3)      # (B, 512, H/32, W/32)

        # --- Декодер с skip-связями ---
        d4 = self.dec4(s4, s3)    # -> (B, 256, H/16, W/16)
        d3 = self.dec3(d4, s2)    # -> (B, 128, H/8,  W/8)
        d2 = self.dec2(d3, s1)    # -> (B, 64,  H/4,  W/4)
        d1 = self.dec1(d2, s0)    # -> (B, 64,  H/2,  W/2)
        d0 = self.dec0(d1, None)  # -> (B, 32,  H,    W)

        return self.head(d0)      # (B, 1, H, W) логиты


# ============================================================================
# Фабрика: выбор варианта по строке
# ============================================================================
def build_detector(variant: str = "smp", **kwargs) -> nn.Module:
    """
    Args:
        variant: 'smp'     -> U-Net + ResNet-34 (предобученный, основной);
                 'scratch' -> U-Net с ResNet-энкодером, реализованный вручную.
    """
    if variant == "smp":
        return build_smp_unet(**kwargs)
    elif variant == "scratch":
        return UNetResNetScratch()
    else:
        raise ValueError(f"Неизвестный variant: {variant!r}. "
                         f"Допустимо: 'smp', 'scratch'.")


# ============================================================================
# Самопроверка: прогоняем случайный тензор через обе модели
# ============================================================================
if __name__ == "__main__":
    x = torch.randn(2, 3, 256, 256)
    print(f"Вход: {tuple(x.shape)}\n")

    print("--- Вариант 'scratch' (ручная реализация) ---")
    model_scratch = build_detector("scratch")
    out = model_scratch(x)
    n_params = sum(p.numel() for p in model_scratch.parameters())
    print(f"Выход: {tuple(out.shape)}")
    print(f"Параметров: {n_params:,}\n")

    print("--- Вариант 'smp' (U-Net + ResNet-34, ImageNet) ---")
    try:
        model_smp = build_detector("smp", encoder_weights=None)  # без скачивания весов
        out = model_smp(x)
        n_params = sum(p.numel() for p in model_smp.parameters())
        print(f"Выход: {tuple(out.shape)}")
        print(f"Параметров: {n_params:,}")
    except ImportError:
        print("segmentation_models_pytorch не установлен — вариант 'smp' пропущен.")

    print("\nОбе модели возвращают (B, 1, H, W) — готово для обучения.")
