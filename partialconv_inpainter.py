"""
Архитектура сети-реставратора: U-Net на частичных свёртках (Partial Convolutions).

Идея метода (Liu et al., 2018, "Image Inpainting for Irregular Holes Using
Partial Convolutions"):

    Обычная свёртка в области дыры считает свёртку по нулям (или мусору) и
    выдаёт замусоренный результат. Частичная свёртка исключает «дырочные»
    пиксели из суммирования и перенормирует результат на долю валидных
    пикселей в окне. Вместе с выходом слой обновляет маску: пиксель
    становится «валидным», если в его окне был хотя бы один валидный пиксель.
    По мере прохода через слои маска постепенно «закрывается».

Здесь partial convolution реализована явно (а не взята из сторонней
библиотеки), чтобы устройство сети можно было объяснить в дипломной работе.

Вход модели:
    image: (B, 3, H, W)  — повреждённое изображение; в области дефектов
                           пиксели обнулены (маскированы)
    mask:  (B, 1, H, W)  — маска ВАЛИДНЫХ пикселей: 1 = пиксель цел,
                           0 = пиксель повреждён (дыра)
Выход:
    (B, 3, H, W) — восстановленное изображение

ВНИМАНИЕ по соглашению о маске:
    Внутри этой модели mask = 1 означает ВАЛИДНЫЙ (целый) пиксель.
    Это обратное соглашение к маске дефектов из детектора, где 1 = дефект.
    Преобразование (инверсия) делается при подготовке входа — см. build_input().
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialConv2d(nn.Module):
    """
    Частичная свёртка (Liu et al., 2018).

    Помимо обычной свёртки по изображению, поддерживает и обновляет маску.

    Математически, для одного окна:
        x' = W · (X ⊙ M) · (sum(1) / sum(M)) + b,   если sum(M) > 0
        x' = 0,                                       если sum(M) = 0
    где X — вход, M — маска валидности, W — веса, b — смещение,
    sum(1)/sum(M) — коэффициент перенормировки на долю валидных пикселей.

    Маска обновляется: m' = 1, если в окне был хотя бы один валидный пиксель.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, stride: int = 1, padding: int = 0,
                 bias: bool = True):
        super().__init__()
        # Основная свёртка по изображению
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=bias,
        )
        # Свёртка для подсчёта суммы маски в окне.
        # Веса = 1, не обучаются. Один выходной канал.
        self.mask_conv = nn.Conv2d(
            1, 1, kernel_size, stride=stride, padding=padding, bias=False,
        )
        nn.init.constant_(self.mask_conv.weight, 1.0)
        for p in self.mask_conv.parameters():
            p.requires_grad = False

        # Размер окна — для коэффициента перенормировки
        self.window_size = kernel_size * kernel_size

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """
        Args:
            x:    (B, C_in, H, W) — вход
            mask: (B, 1, H, W)    — маска валидности (1 = цел, 0 = дыра)
        Returns:
            out:      (B, C_out, H', W') — выход свёртки
            new_mask: (B, 1, H', W')     — обновлённая маска
        """
        # Свёртка по замаскированному входу
        out = self.conv(x * mask)

        # Сумма маски в каждом окне (без градиента)
        with torch.no_grad():
            mask_sum = self.mask_conv(mask)  # (B, 1, H', W')

        # Коэффициент перенормировки = window_size / sum(mask).
        # Там, где sum=0 (окно целиком в дыре), коэффициент обнуляем.
        no_update = (mask_sum == 0)
        mask_sum_clamped = mask_sum.masked_fill(no_update, 1.0)
        ratio = self.window_size / mask_sum_clamped

        # Вычитаем смещение, домножаем на ratio, прибавляем обратно —
        # перенормировке подвергается только свёрточная часть, не bias
        if self.conv.bias is not None:
            bias = self.conv.bias.view(1, -1, 1, 1)
            out = (out - bias) * ratio + bias
        else:
            out = out * ratio

        # Обнуляем выход там, где окно целиком в дыре
        out = out.masked_fill(no_update, 0.0)

        # Обновляем маску: валидна, если в окне был хоть один валидный пиксель
        new_mask = (~no_update).float()

        return out, new_mask


class PCEncoderBlock(nn.Module):
    """Блок энкодера: PartialConv (stride=2) -> BatchNorm -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, bn: bool = True):
        super().__init__()
        self.pconv = PartialConv2d(
            in_channels, out_channels, kernel_size,
            stride=2, padding=kernel_size // 2,
        )
        self.bn = nn.BatchNorm2d(out_channels) if bn else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        x, mask = self.pconv(x, mask)
        if self.bn is not None:
            x = self.bn(x)
        x = F.relu(x, inplace=True)
        return x, mask


class PCDecoderBlock(nn.Module):
    """
    Блок декодера:
      upsample входа и маски -> конкатенация со skip-связью ->
      PartialConv (stride=1) -> BatchNorm -> LeakyReLU.
    """

    def __init__(self, in_channels: int, skip_channels: int,
                 out_channels: int, bn: bool = True):
        super().__init__()
        self.pconv = PartialConv2d(
            in_channels + skip_channels, out_channels, kernel_size=3,
            stride=1, padding=1,
        )
        self.bn = nn.BatchNorm2d(out_channels) if bn else None

    def forward(self, x, mask, skip_x, skip_mask):
        # Увеличиваем разрешение входа и его маски в 2 раза
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        mask = F.interpolate(mask, scale_factor=2, mode="nearest")

        # Подгоняем под размер skip-связи (на случай нечётных размеров)
        if x.shape[-2:] != skip_x.shape[-2:]:
            x = F.interpolate(x, size=skip_x.shape[-2:], mode="nearest")
            mask = F.interpolate(mask, size=skip_x.shape[-2:], mode="nearest")

        # Конкатенация изображения и маски со skip-связью
        x = torch.cat([x, skip_x], dim=1)
        mask = torch.cat([mask, skip_mask], dim=1)
        # PartialConv ожидает одноканальную маску — берём максимум по каналам
        mask = mask.max(dim=1, keepdim=True)[0]

        x, mask = self.pconv(x, mask)
        if self.bn is not None:
            x = self.bn(x)
        x = F.leaky_relu(x, negative_slope=0.2, inplace=True)
        return x, mask


class PConvUNet(nn.Module):
    """
    U-Net на частичных свёртках для инпейнтинга.

    Энкодер постепенно сжимает изображение и закрывает маску, декодер
    восстанавливает разрешение, skip-связи передают детали неповреждённых
    областей.

    Args:
        in_channels:   каналов на входе (3 для RGB)
        base_channels: каналов на первом уровне энкодера
        depth:         число уровней понижения разрешения

    При base_channels=64, depth=5, входе 256x256:
        enc1  128x128  x64
        enc2   64x64   x128
        enc3   32x32   x256
        enc4   16x16   x512
        enc5    8x8    x512   <- bottleneck
        dec5 ... dec1  обратно до 256x256
        выход 256x256  x3
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64,
                 depth: int = 5):
        super().__init__()
        self.depth = depth

        # --- Энкодер ---
        self.enc_blocks = nn.ModuleList()
        ch = in_channels
        enc_out_channels = []
        for i in range(depth):
            out_ch = base_channels * min(2 ** i, 8)  # 64,128,256,512,512,...
            # В первом блоке BatchNorm не ставят (как в оригинале)
            self.enc_blocks.append(
                PCEncoderBlock(ch, out_ch, kernel_size=(7 if i == 0 else 3),
                               bn=(i != 0))
            )
            enc_out_channels.append(out_ch)
            ch = out_ch

        # --- Декодер ---
        self.dec_blocks = nn.ModuleList()
        for i in range(depth):
            # Вход декодера — выход предыдущего уровня (или bottleneck)
            in_ch = enc_out_channels[depth - 1 - i]
            if i == 0:
                prev_ch = enc_out_channels[-1]
            else:
                prev_ch = dec_out_prev
            # skip — выход симметричного уровня энкодера; для последнего
            # уровня skip — это вход сети (RGB)
            if depth - 2 - i >= 0:
                skip_ch = enc_out_channels[depth - 2 - i]
                out_ch = skip_ch
            else:
                skip_ch = in_channels
                out_ch = base_channels
            self.dec_blocks.append(
                PCDecoderBlock(prev_ch, skip_ch, out_ch,
                               bn=(i != depth - 1))
            )
            dec_out_prev = out_ch

        # Финальная свёртка 1x1 в RGB
        self.final = nn.Conv2d(base_channels, in_channels, kernel_size=1)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: (B, 3, H, W) — повреждённое изображение (дыры обнулены)
            mask:  (B, 1, H, W) — маска валидности (1 = цел, 0 = дыра)
        Returns:
            (B, 3, H, W) — восстановленное изображение
        """
        # Сохраняем входы как самую глубокую skip-связь
        enc_features = [(image, mask)]

        x, m = image, mask
        for block in self.enc_blocks:
            x, m = block(x, m)
            enc_features.append((x, m))  # сохраняем выход каждого уровня

        # enc_features = [(вход), (enc1), (enc2), ..., (encN)]
        # x, m сейчас — выход bottleneck

        for i, block in enumerate(self.dec_blocks):
            # skip берём с уровня на единицу выше текущего
            skip_x, skip_m = enc_features[self.depth - 1 - i]
            x, m = block(x, m, skip_x, skip_m)

        return self.final(x)


def build_restorer(base_channels: int = 64, depth: int = 5) -> PConvUNet:
    """Фабрика реставратора с параметрами по умолчанию."""
    return PConvUNet(in_channels=3, base_channels=base_channels, depth=depth)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Проверка архитектуры
if __name__ == "__main__":
    model = build_restorer()
    n = count_parameters(model)
    print(f"PConvUNet: {n:,} обучаемых параметров (~{n/1e6:.1f} млн)")

    image = torch.randn(2, 3, 256, 256)
    mask = (torch.rand(2, 1, 256, 256) > 0.3).float()  # ~70% валидных
    with torch.no_grad():
        out = model(image, mask)
    print(f"Вход image {tuple(image.shape)}, mask {tuple(mask.shape)}")
    print(f"Выход {tuple(out.shape)}")
    assert out.shape == image.shape, "Форма выхода не совпала со входом!"
    print("Архитектура реставратора корректна.")
