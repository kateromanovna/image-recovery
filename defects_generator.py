"""
Генератор синтетических дефектов для старых цветных плёночных фотографий.

Дефекты, которые мы моделируем:
    - Царапины (тонкие линии случайной формы, обычно светлые на цветной плёнке)
    - Заломы (длинные перегибы бумаги/эмульсии: светлая полоса, иногда с тенью)
    - Пятна (округлые/блуждающие области локального изменения цвета — влага, плесень)
    - Пыль (мелкий полупрозрачный сор разных землистых оттенков)
    - Гауссов шум (зерно плёнки)

Каждый метод возвращает ИЗОБРАЖЕНИЕ с дефектом и БИНАРНУЮ МАСКУ дефекта (1 = дефект, 0 = чистый).
Маска используется как ground truth для обучения детектора и как известная "дырка" для инпейнтера.

Использование:
    gen = DefectGenerator(seed=42)
    corrupted, mask = gen.apply_random_defects(clean_image)

Тестирование (выводит примеры):
    python defects_generator.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass
class DefectConfig:
    """Параметры генерации дефектов. Все вероятности в [0, 1]."""

    # Вероятности применения каждого типа дефекта
    p_scratches: float = 0.7
    p_creases: float = 0.4
    p_blots: float = 0.5
    p_dust: float = 0.7
    p_gaussian_noise: float = 0.8

    # Параметры царапин
    scratches_count_range: tuple[int, int] = (1, 6)
    scratch_length_ratio_range: tuple[float, float] = (0.1, 0.6)  # доля от max(H, W)
    scratch_width_range: tuple[int, int] = (1, 3)
    scratch_brightness_range: tuple[int, int] = (200, 255)  # светлые, типично для цв. плёнки

    # Параметры заломов (перегибы бумаги/эмульсии).
    # По опыту реставраторов, на отпечатках заломы чаще ТОНКИЕ и СВЕТЛЫЕ
    # (по линии сгиба эмульсия светлеет). Тёмная полоса-тень — более редкий
    # вариант (матовая бумага, плёнка), включается с вероятностью crease_shadow_prob.
    creases_count_range: tuple[int, int] = (1, 2)
    crease_width_range: tuple[int, int] = (2, 3)            # чуть толще, чем были (1-2)
    crease_light_brightness: tuple[int, int] = (228, 255)   # светлая полоса (сгиб)
    crease_dark_brightness: tuple[int, int] = (40, 90)      # тень темнее -> контрастнее
    crease_blur_range: tuple[float, float] = (0.4, 1.0)     # чётче (было 0.5-1.2)
    crease_offset_range: tuple[int, int] = (1, 3)           # тень рядом со светлой полосой
    # Тень — главный источник контраста: светлый залом на светлом небе
    # сам по себе невидим, а вот тёмная кромка делает его заметным.
    # Поэтому подняли вероятность тени с 0.3 до 0.6.
    crease_shadow_prob: float = 0.6                         # вероятность, что у залома есть тень

    # Параметры пятен.
    # Цвета — приглушённые, "земляные": реальные пятна от влаги/химии/плесени
    # не бывают насыщенными, они блёклые и полупрозрачные.
    blots_count_range: tuple[int, int] = (1, 4)
    # Минимальный радиус подняли с 6 до 10: совсем мелкие пятна детектор
    # почти не вытягивает, да и реальные следы от влаги обычно заметные.
    blot_radius_range: tuple[int, int] = (10, 32)
    blot_color_choices: tuple = (
        (150, 120, 90),   # тускло-коричневое (влага)
        (165, 140, 110),  # серо-бежевое
        (135, 125, 95),   # оливково-бурое (плесень)
        (180, 165, 140),  # выцветшее светло-бежевое
        (110, 100, 85),   # тёмно-бурое (старое окисление)
        (145, 130, 120),  # розовато-серое (деградация красителя)
    )
    blot_irregular_prob: float = 0.5   # доля пятен неправильной "блуждающей" формы
    # Непрозрачность пятна (доля цвета пятна в смеси с фоном).
    # Подняли до (0.68, 0.95): на пёстром или "земляном" фоне (толпа, песок,
    # листва) пятна цвета земли сливаются даже при умеренной альфе, и их
    # не видит ни детектор, ни человек. Высокая альфа делает пятна
    # уверенно различимыми; полной непрозрачности (1.0) избегаем, чтобы
    # сохранить эффект полупрозрачного красителя.
    blot_alpha_range: tuple[float, float] = (0.68, 0.95)


    # Параметры пыли.
    # Пыль теперь основной "мелкий" дефект (импульсный шум убран).
    # Цвета приглушённые и разнообразные. Раньше палитра содержала почти
    # чёрный (35,30,28) и почти белый (240,240,235) — на фото это выглядело
    # как резкие чёрно-белые точки с "вырезанными" контурами. Сузили
    # яркостный размах и добавили землистых оттенков, чтобы пыль смотрелась
    # естественнее.
    dust_count_range: tuple[int, int] = (30, 250)
    dust_radius_range: tuple[int, int] = (1, 3)
    dust_color_choices: tuple = (
        (225, 220, 210),  # светлая ворсинка (не чисто белая)
        (200, 195, 183),  # бледно-серо-бежевая
        (150, 138, 120),  # светло-коричневая
        (118, 104, 88),   # бурая пылинка
        (92, 80, 68),     # тёмно-бурая
        (72, 64, 58),     # тёмная крошка (не чёрная)
    )
    # Полупрозрачность пылинок (0..255). Раньше пыль накладывалась
    # непрозрачно — отсюда "наклеенный" вид. Теперь частицы частично
    # просвечивают, как реальный мелкий сор.
    dust_alpha_range: tuple[int, int] = (90, 200)
    # Лёгкое размытие всего слоя пыли смягчает контуры — точки перестают
    # выглядеть вырезанными ножницами.
    dust_blur: float = 0.6

    # Параметры гауссова шума (зерно плёнки)
    gaussian_sigma_range: tuple[float, float] = (3.0, 12.0)


class DefectGenerator:
    """
    Генерирует синтетические дефекты на чистых изображениях.

    На вход принимает PIL.Image или np.ndarray (H, W, 3) в формате uint8.
    Возвращает (degraded_image, defect_mask) того же размера.
    """

    def __init__(self, config: Optional[DefectConfig] = None, seed: Optional[int] = None):
        self.cfg = config or DefectConfig()
        self.rng = np.random.default_rng(seed)
        # Отдельный random для PIL операций (он не принимает numpy generator)
        self._py_rng = random.Random(seed)

    # -------------------------------------------------------------------------
    # API
    # -------------------------------------------------------------------------
    def apply_random_defects(
        self, image: Image.Image | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Применяет случайный набор дефектов к изображению.

        Returns:
            corrupted: np.ndarray (H, W, 3), uint8
            mask: np.ndarray (H, W), uint8, значения {0, 255}
                  255 = пиксель повреждён ЛОКАЛЬНЫМ дефектом
                        (царапина / залом / пятно / пыль)
                  Гауссов шум в маску НЕ включается, т.к. он глобальный.
        """
        img = self._to_numpy(image)
        H, W = img.shape[:2]
        mask = np.zeros((H, W), dtype=np.uint8)

        # Применяем в порядке: глобальные эффекты первыми, локальные поверх
        if self.rng.random() < self.cfg.p_gaussian_noise:
            img = self._add_gaussian_noise(img)

        if self.rng.random() < self.cfg.p_dust:
            img, m = self._add_dust(img)
            mask = np.maximum(mask, m)

        if self.rng.random() < self.cfg.p_blots:
            img, m = self._add_blots(img)
            mask = np.maximum(mask, m)

        if self.rng.random() < self.cfg.p_creases:
            img, m = self._add_creases(img)
            mask = np.maximum(mask, m)

        if self.rng.random() < self.cfg.p_scratches:
            img, m = self._add_scratches(img)
            mask = np.maximum(mask, m)

        return img, mask

    # -------------------------------------------------------------------------
    # Отдельные дефекты (можно вызывать поштучно для отладки)
    # -------------------------------------------------------------------------
    def _add_gaussian_noise(self, img: np.ndarray) -> np.ndarray:
        """Гауссов шум — имитирует зерно плёнки. Глобальный, в маску не идёт."""
        sigma = self.rng.uniform(*self.cfg.gaussian_sigma_range)
        noise = self.rng.normal(0, sigma, img.shape)
        noisy = img.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def _add_dust(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Пыль и мелкий сор на плёнке/сканере.

        Чтобы пыль выглядела естественно (а не как наклеенные чёрно-белые
        точки), частицы рисуются на ОТДЕЛЬНОМ RGBA-слое с полупрозрачностью,
        затем весь слой слегка размывается и накладывается на фон. Так
        контуры смягчаются, а сами пылинки частично просвечивают.

        Реалистичная пыль разнообразна по цвету (светлые ворсинки, бурые
        крошки, тёмные точки) и по форме: часть — округлые точки, часть —
        вытянутые ворсинки. Цвета берутся из палитры dust_color_choices.
        """
        H, W = img.shape[:2]
        n = int(self.rng.integers(*self.cfg.dust_count_range))

        base = Image.fromarray(img).convert("RGBA")
        # Пыль рисуем на прозрачном слое — потом размоем и наложим с альфой
        dust_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        mask_pil = Image.new("L", (W, H), 0)
        draw_dust = ImageDraw.Draw(dust_layer)
        draw_msk = ImageDraw.Draw(mask_pil)

        for _ in range(n):
            cx = int(self.rng.integers(0, W))
            cy = int(self.rng.integers(0, H))
            r = int(self.rng.integers(*self.cfg.dust_radius_range))
            color = self._py_rng.choice(self.cfg.dust_color_choices)
            # Полупрозрачность конкретной пылинки
            a = int(self.rng.integers(*self.cfg.dust_alpha_range))
            fill = (color[0], color[1], color[2], a)

            if self.rng.random() < 0.25:
                # Вытянутая ворсинка — короткая линия под случайным углом
                angle = self.rng.uniform(0, 2 * math.pi)
                length = r * self.rng.uniform(2.0, 5.0)
                x2 = cx + length * math.cos(angle)
                y2 = cy + length * math.sin(angle)
                w = max(1, r // 2)
                draw_dust.line([(cx, cy), (x2, y2)], fill=fill, width=w)
                draw_msk.line([(cx, cy), (x2, y2)], fill=255, width=w)
            else:
                # Округлая точка, слегка эллиптическая (не идеальный круг)
                rx = max(1, int(r * self.rng.uniform(0.7, 1.3)))
                ry = max(1, int(r * self.rng.uniform(0.7, 1.3)))
                draw_dust.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill)
                draw_msk.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)

        # Размываем слой целиком — контуры теряют "вырезанный" вид
        if self.cfg.dust_blur > 0:
            dust_layer = dust_layer.filter(
                ImageFilter.GaussianBlur(self.cfg.dust_blur)
            )
        out = Image.alpha_composite(base, dust_layer).convert("RGB")
        return np.array(out), np.array(mask_pil)

    def _add_blots(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Пятна — области локального изменения цвета (влага, химия, плесень).

        Форма пятна выбирается случайно одним из двух способов:
          1. Эллиптическая база + мультипликативный шум — компактные пятна
             с рваными краями.
          2. "Блуждающая" форма — несколько перекрывающихся кругов вдоль
             случайной траектории (random walk). Даёт вытянутые, изогнутые
             пятна неправильной формы — как реальные потёки и разводы.
        Затем форма размывается, и цвет накладывается с прозрачностью.
        Цвета — приглушённые "земляные" из палитры blot_color_choices.
        """
        H, W = img.shape[:2]
        n = int(self.rng.integers(*self.cfg.blots_count_range))

        result = img.astype(np.float32)
        mask = np.zeros((H, W), dtype=np.uint8)

        for _ in range(n):
            cx = int(self.rng.integers(0, W))
            cy = int(self.rng.integers(0, H))
            r = int(self.rng.integers(*self.cfg.blot_radius_range))
            color = np.array(self._py_rng.choice(self.cfg.blot_color_choices),
                             dtype=np.float32)
            # Пятна полупрозрачные и блёклые — реальные пятна не "красят" сильно
            max_alpha = self.rng.uniform(*self.cfg.blot_alpha_range)

            if self.rng.random() < self.cfg.blot_irregular_prob:
                alpha_full = self._blot_shape_walking(H, W, cx, cy, r)
            else:
                alpha_full = self._blot_shape_elliptic(H, W, cx, cy, r)

            if alpha_full is None:
                continue

            # Размытие краёв
            alpha_pil = Image.fromarray((alpha_full * 255).astype(np.uint8))
            alpha_pil = alpha_pil.filter(
                ImageFilter.GaussianBlur(self.rng.uniform(2.0, 4.5))
            )
            # shape_norm — форма пятна в [0,1] ДО домножения на непрозрачность.
            # Маску строим именно по ней: иначе при низком max_alpha порог
            # отсекал бы края реально изменённого пятна, и GT-маска
            # оказывалась бы меньше самого дефекта.
            shape_norm = np.array(alpha_pil, dtype=np.float32) / 255.0
            alpha_full = shape_norm * max_alpha

            # Накладываем цвет
            a = alpha_full[..., None]
            result = result * (1 - a) + color * a

            # Маска: пиксель повреждён там, где форма пятна заметна.
            # Порог по форме (не по финальной альфе) — захватывает всё пятно,
            # включая полупрозрачные края.
            mask = np.maximum(mask, (shape_norm > 0.15).astype(np.uint8) * 255)

        return np.clip(result, 0, 255).astype(np.uint8), mask

    def _blot_shape_elliptic(
        self, H: int, W: int, cx: int, cy: int, r: int
    ) -> Optional[np.ndarray]:
        """Компактное пятно: эллипс, разрушенный мультипликативным шумом."""
        pad = int(r * 2.5)
        y0, y1 = max(0, cy - pad), min(H, cy + pad)
        x0, x1 = max(0, cx - pad), min(W, cx + pad)
        if y1 <= y0 or x1 <= x0:
            return None

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        rx = r * self.rng.uniform(0.7, 1.3)
        ry = r * self.rng.uniform(0.7, 1.3)
        ellipse = 1.0 - (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        ellipse = np.clip(ellipse, 0, 1)
        noise = self.rng.uniform(0.3, 1.4, size=ellipse.shape).astype(np.float32)
        local = np.clip(ellipse * noise, 0, 1)

        full = np.zeros((H, W), dtype=np.float32)
        full[y0:y1, x0:x1] = local
        return full

    def _blot_shape_walking(
        self, H: int, W: int, cx: int, cy: int, r: int
    ) -> Optional[np.ndarray]:
        """
        Пятно неправильной формы: рисуем цепочку перекрывающихся кругов
        вдоль случайной траектории (random walk). Радиус кругов плавно
        меняется. Результат — вытянутая изогнутая клякса.
        """
        shape = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(shape)

        n_steps = int(self.rng.integers(6, 16))
        x, y = float(cx), float(cy)
        angle = self.rng.uniform(0, 2 * math.pi)
        # Базовый радиус "кисти" — меньше, чем r, чтобы суммарное пятно было ~r
        brush = max(2.0, r * 0.6)

        for _ in range(n_steps):
            # Шаг по траектории
            step = brush * self.rng.uniform(0.6, 1.2)
            angle += self.rng.normal(0, 0.9)   # заметное виляние — изогнутость
            x += step * math.cos(angle)
            y += step * math.sin(angle)
            # Плавно меняем радиус кисти
            brush *= self.rng.uniform(0.82, 1.18)
            brush = float(np.clip(brush, 2.0, r * 1.2))
            draw.ellipse(
                [x - brush, y - brush, x + brush, y + brush], fill=255
            )

        arr = np.array(shape, dtype=np.float32) / 255.0
        if arr.max() == 0:
            return None
        # Лёгкий мультипликативный шум, чтобы края не были гладкими
        noise = self.rng.uniform(0.5, 1.2, size=arr.shape).astype(np.float32)
        return np.clip(arr * noise, 0, 1)

    def _add_scratches(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Царапины — тонкие извилистые линии. Реализованы как Безье-подобные
        кривые из нескольких прямых сегментов.
        """
        H, W = img.shape[:2]
        n = int(self.rng.integers(*self.cfg.scratches_count_range))

        pil = Image.fromarray(img)
        mask_pil = Image.new("L", (W, H), 0)
        draw_img = ImageDraw.Draw(pil)
        draw_msk = ImageDraw.Draw(mask_pil)

        for _ in range(n):
            length = int(
                max(H, W) * self.rng.uniform(*self.cfg.scratch_length_ratio_range)
            )
            width = int(self.rng.integers(*self.cfg.scratch_width_range))
            brightness = int(
                self.rng.integers(*self.cfg.scratch_brightness_range)
            )
            color = (brightness, brightness, brightness)

            # Стартовая точка и общее направление
            x0 = int(self.rng.integers(0, W))
            y0 = int(self.rng.integers(0, H))
            angle = self.rng.uniform(0, 2 * math.pi)

            # Разбиваем царапину на сегменты с лёгким шевелением направления
            n_segments = max(3, length // 20)
            points = [(x0, y0)]
            cur_x, cur_y = x0, y0
            for _ in range(n_segments):
                step = length / n_segments
                # Лёгкое отклонение угла — царапина не идеально прямая
                angle += self.rng.normal(0, 0.15)
                cur_x += step * math.cos(angle)
                cur_y += step * math.sin(angle)
                points.append((int(cur_x), int(cur_y)))

            # Рисуем линию по сегментам
            draw_img.line(points, fill=color, width=width)
            draw_msk.line(points, fill=255, width=width)

        return np.array(pil), np.array(mask_pil)

    def _add_creases(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Заломы — перегибы бумаги/эмульсии.

        Визуально отличаются от царапин:
          - длинные, проходят через значительную часть кадра,
            обычно начинаются и заканчиваются у края;
          - почти прямые, с очень слабой кривизной.

        По опыту реставраторов, на отпечатках залом чаще всего —
        ТОНКАЯ СВЕТЛАЯ линия (по линии сгиба эмульсия светлеет).
        Поэтому основа залома — тонкая светлая полоса. Тёмная полоса-тень
        добавляется лишь иногда (с вероятностью crease_shadow_prob) и
        вплотную к светлой — это вариант для матовой бумаги/плёнки.
        В маску идут все нарисованные полосы.
        """
        H, W = img.shape[:2]
        n = int(self.rng.integers(*self.cfg.creases_count_range))

        result = Image.fromarray(img).convert("RGB")
        mask_pil = Image.new("L", (W, H), 0)

        for _ in range(n):
            width = int(self.rng.integers(*self.cfg.crease_width_range))
            light = int(self.rng.integers(*self.cfg.crease_light_brightness))
            blur = self.rng.uniform(*self.cfg.crease_blur_range)
            has_shadow = self.rng.random() < self.cfg.crease_shadow_prob

            # Залом идёт от одного края кадра к другому.
            p_start = self._random_border_point(H, W)
            p_end = self._random_border_point(H, W)
            while math.dist(p_start, p_end) < max(H, W) * 0.5:
                p_end = self._random_border_point(H, W)

            x0, y0 = p_start
            x1, y1 = p_end
            # Осевая линия с очень лёгкой кривизной
            n_segments = 6
            axis_pts = []
            dx, dy = x1 - x0, y1 - y0
            seg_len = math.hypot(dx, dy) + 1e-6
            perp_x, perp_y = -dy / seg_len, dx / seg_len
            for i in range(n_segments + 1):
                t = i / n_segments
                bx = x0 + dx * t
                by = y0 + dy * t
                # смещение максимально в середине, ноль на концах
                wobble = math.sin(t * math.pi) * self.rng.normal(0, max(H, W) * 0.015)
                axis_pts.append((bx + perp_x * wobble, by + perp_y * wobble))

            # Рисуем на отдельном RGBA-слое, чтобы можно было размыть
            layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            layer_draw = ImageDraw.Draw(layer)
            msk_draw = ImageDraw.Draw(mask_pil)

            if has_shadow:
                # Тёмная тень — вплотную к светлой полосе, чуть тусклее
                offset = int(self.rng.integers(*self.cfg.crease_offset_range))
                dark = int(self.rng.integers(*self.cfg.crease_dark_brightness))
                dark_pts = [(px - perp_x * offset, py - perp_y * offset)
                            for px, py in axis_pts]
                layer_draw.line(dark_pts, fill=(dark, dark, dark, 200), width=width)
                msk_draw.line(dark_pts, fill=255, width=width + 1)

            # Светлая полоса — основа залома
            layer_draw.line(
                axis_pts, fill=(light, light, light, 255), width=width
            )
            msk_draw.line(axis_pts, fill=255, width=width + 1)

            layer = layer.filter(ImageFilter.GaussianBlur(blur))
            result = Image.alpha_composite(result.convert("RGBA"), layer).convert("RGB")

        return np.array(result), np.array(mask_pil)

    def _random_border_point(self, H: int, W: int) -> tuple[float, float]:
        """Возвращает случайную точку на одной из 4 границ изображения."""
        side = int(self.rng.integers(0, 4))
        if side == 0:      # верх
            return (float(self.rng.integers(0, W)), 0.0)
        elif side == 1:    # низ
            return (float(self.rng.integers(0, W)), float(H - 1))
        elif side == 2:    # лево
            return (0.0, float(self.rng.integers(0, H)))
        else:              # право
            return (float(W - 1), float(self.rng.integers(0, H)))

    # -------------------------------------------------------------------------
    # Утилиты
    # -------------------------------------------------------------------------
    @staticmethod
    def _to_numpy(image: Image.Image | np.ndarray) -> np.ndarray:
        if isinstance(image, Image.Image):
            arr = np.array(image.convert("RGB"))
        elif isinstance(image, np.ndarray):
            arr = image.copy()
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        return arr


# ============================================================================
# Демонстрация: создаём тестовое изображение и применяем все типы дефектов
# ============================================================================
def _make_test_image(H: int = 256, W: int = 256) -> Image.Image:
    """
    Создаём искусственное цветное изображение для теста.

    Имитируем спокойный "пейзаж": небо-градиент сверху, земля снизу.
    Спокойный фон важен, чтобы блёклые полупрозрачные дефекты (пятна)
    были различимы — на пёстром фоне их не видно.
    """
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    horizon = int(H * 0.55)
    for y in range(H):
        if y < horizon:
            # Небо: от светло-голубого вверху к белёсому у горизонта
            t = y / horizon
            r = int(150 + 80 * t)
            g = int(180 + 60 * t)
            b = int(220 + 30 * t)
        else:
            # Земля: от тёпло-зелёного к коричневатому
            t = (y - horizon) / (H - horizon)
            r = int(110 + 50 * t)
            g = int(130 - 30 * t)
            b = int(70 - 20 * t)
        arr[y, :] = [r, g, b]
    # Пара мягких объектов для структуры (не кричаще-ярких)
    arr[horizon - 30:horizon, 40:90] = [90, 110, 60]    # куст
    arr[horizon - 55:horizon, 150:175] = [120, 90, 70]  # ствол/постройка
    return Image.fromarray(arr)


def _demo():
    """Применяет каждый дефект отдельно + комбинированный, сохраняет результаты."""
    out_dir = Path(__file__).parent / "demo_outputs"
    out_dir.mkdir(exist_ok=True)

    img = _make_test_image()
    img.save(out_dir / "00_original.png")

    gen = DefectGenerator(seed=42)
    arr = np.array(img)

    # По одному дефекту
    cases = [
        ("01_gaussian_noise", lambda: (gen._add_gaussian_noise(arr), np.zeros(arr.shape[:2], dtype=np.uint8))),
        ("02_dust", lambda: gen._add_dust(arr)),
        ("03_blots", lambda: gen._add_blots(arr)),
        ("04_scratches", lambda: gen._add_scratches(arr)),
        ("05_creases", lambda: gen._add_creases(arr)),
    ]
    for name, fn in cases:
        out, msk = fn()
        Image.fromarray(out).save(out_dir / f"{name}_image.png")
        Image.fromarray(msk).save(out_dir / f"{name}_mask.png")
        print(f"  {name}: image + mask saved")

    # Все дефекты вместе (полный сценарий)
    for i in range(3):
        gen2 = DefectGenerator(seed=100 + i)
        out, msk = gen2.apply_random_defects(img)
        Image.fromarray(out).save(out_dir / f"06_combined_{i}_image.png")
        Image.fromarray(msk).save(out_dir / f"06_combined_{i}_mask.png")
        coverage = (msk > 0).mean() * 100
        print(f"  06_combined_{i}: defect coverage = {coverage:.2f}% of pixels")

    print(f"\nДемо-выходы в: {out_dir}")
    return out_dir


if __name__ == "__main__":
    _demo()
