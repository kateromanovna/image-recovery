"""
Подготовка датасета для обучения детектора дефектов и реставратора.

Что делает скрипт:
    1. Берёт папку с чистыми изображениями (любой источник: Places365, DIV2K, ...).
    2. Каждое изображение приводит к нужному размеру (по умолчанию 256x256).
    3. Прогоняет через DefectGenerator -> получает (corrupted, mask).
    4. Сохраняет тройку (clean, corrupted, mask) на диск.
    5. Делит на train / val / test со стратификацией по "уровню повреждённости"
       (чтобы во всех выборках были и слабо, и сильно повреждённые примеры).
    6. Пишет манифест-CSV со списком всех примеров и метаданными.

Структура выхода:
    output_dir/
        clean/      00000.png, 00001.png, ...
        corrupted/  00000.png, 00001.png, ...
        mask/       00000.png, 00001.png, ...   (одноканальные, 0/255)
        manifest.csv   (id, split, defect_coverage)

Почему именно так:
    - Храним PNG, а не .npy/.pt: PNG занимает меньше места, легко
      просмотреть глазами, не привязан к версии PyTorch.
    - clean/corrupted/mask с одинаковыми именами — DataLoader просто
      читает три файла по id. Никаких сложных форматов.
    - Манифест-CSV с заранее зафиксированным split — это гарантия
      воспроизводимости: один раз разделили, дальше все скрипты
      читают тот же split. (По образцу того, как Сопегин фиксировал
      инициализацию ГПСЧ ради воспроизводимости эксперимента.)

Использование:
    python prepare_dataset.py \
        --input_dir  /path/to/places365_clean \
        --output_dir ./dataset \
        --image_size 256 \
        --max_images 10000 \
        --seed 42
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image

from defects_generator import DefectGenerator, DefectConfig

# Расширения, которые считаем изображениями
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(input_dir: Path) -> list[Path]:
    """Рекурсивно собирает все изображения из папки."""
    files = [
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    files.sort()  # детерминированный порядок до перемешивания
    return files


def download_places365(root: Path) -> Path:
    """
    Скачивает Places365 (validation split, small images 256x256) через
    torchvision и возвращает путь к папке с изображениями.

    Почему val split, а не train: train — это 1.8 млн изображений и
    десятки ГБ, что избыточно. Validation split — 36 500 изображений,
    ~2 ГБ, разнообразие сцен то же самое (365 категорий). Для нашей
    задачи (нам нужны просто РАЗНЫЕ чистые фотографии, метки классов
    не используются) val split полностью достаточен.

    Требует: pip install torch torchvision
    """
    try:
        from torchvision.datasets import Places365
    except ImportError:
        raise SystemExit(
            "Для --download_places365 нужен torchvision.\n"
            "Установите: pip install torch torchvision"
        )

    root.mkdir(parents=True, exist_ok=True)
    print(f"Скачивание Places365 (val, small 256x256) в {root} ...")
    print("Объём ~2 ГБ, скачивание может занять время.")
    Places365(root=str(root), split="val", small=True, download=True)

    # torchvision распаковывает small-версию в подпапку val_256/
    images_dir = root / "val_256"
    if not images_dir.exists():
        images_dir = root  # запасной вариант
    print(f"Изображения Places365: {images_dir}")
    return images_dir


def load_and_resize(path: Path, size: int) -> Image.Image | None:
    """
    Загружает изображение, конвертирует в RGB, приводит к квадрату size x size.

    Стратегия ресайза: центральный кроп до квадрата, затем resize.
    Так не искажаются пропорции (что было бы при простом resize
    прямоугольника в квадрат).

    Возвращает None, если файл битый.
    """
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        print(f"  [skip] не удалось открыть {path.name}: {e}")
        return None

    w, h = img.size
    # Центральный квадратный кроп
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    # Ресайз до целевого размера
    img = img.resize((size, size), Image.LANCZOS)
    return img


def assign_splits(
    coverages: list[float],
    seed: int,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> list[str]:
    """
    Делит примеры на train/val/test со стратификацией по уровню повреждённости.

    Зачем стратификация: если просто случайно разделить, может случиться,
    что в тест попадут только слабо повреждённые примеры — тогда оценка
    будет смещённой. Делим примеры на 3 страты по defect_coverage
    (низкая / средняя / высокая повреждённость) и из каждой страты
    набираем train/val/test в нужной пропорции. Это аналог стратификации
    по классам, как у Сопегина при разбиении антигенных анализов.

    Возвращает список строк "train"/"val"/"test" в порядке исходных индексов.
    """
    n = len(coverages)
    rng = random.Random(seed)

    # Границы страт — по терцилям распределения покрытия
    sorted_cov = sorted(coverages)
    t1 = sorted_cov[n // 3]
    t2 = sorted_cov[2 * n // 3]

    def stratum(c: float) -> int:
        if c <= t1:
            return 0
        elif c <= t2:
            return 1
        return 2

    # Группируем индексы по стратам
    strata: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for idx, c in enumerate(coverages):
        strata[stratum(c)].append(idx)

    splits = [""] * n
    for _, indices in strata.items():
        rng.shuffle(indices)
        n_s = len(indices)
        if n_s == 0:
            continue
        n_test = int(n_s * test_ratio)
        n_val = int(n_s * val_ratio)
        # На малых датасетах int(...) может дать 0 — гарантируем хотя бы
        # по одному примеру в val и test, если в страте есть что делить.
        if n_s >= 3:
            n_test = max(1, n_test)
            n_val = max(1, n_val)
        for i, idx in enumerate(indices):
            if i < n_test:
                splits[idx] = "test"
            elif i < n_test + n_val:
                splits[idx] = "val"
            else:
                splits[idx] = "train"
    return splits


def main():
    parser = argparse.ArgumentParser(
        description="Подготовка датасета: генерация троек clean/corrupted/mask"
    )
    parser.add_argument("--input_dir", type=Path, default=None,
                        help="Папка с чистыми изображениями "
                             "(не нужна, если задан --download_places365)")
    parser.add_argument("--download_places365", action="store_true",
                        help="Автоматически скачать Places365 (val, small)")
    parser.add_argument("--places365_root", type=Path, default=Path("./places365_raw"),
                        help="Куда скачивать Places365")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Куда сохранить подготовленный датасет")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Размер стороны квадратного изображения")
    parser.add_argument("--max_images", type=int, default=None,
                        help="Ограничить число изображений (для отладки/времени)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed для воспроизводимости")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    # Параметры плотности пыли — для реальных данных меньше, чем дефолт
    parser.add_argument("--dust_min", type=int, default=30)
    parser.add_argument("--dust_max", type=int, default=120)
    args = parser.parse_args()

    # --- Подготовка папок ---
    clean_dir = args.output_dir / "clean"
    corrupted_dir = args.output_dir / "corrupted"
    mask_dir = args.output_dir / "mask"
    for d in (clean_dir, corrupted_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- Определяем источник изображений ---
    if args.download_places365:
        input_dir = download_places365(args.places365_root)
    elif args.input_dir is not None:
        input_dir = args.input_dir
    else:
        raise SystemExit(
            "Укажите либо --input_dir <папка>, либо --download_places365"
        )

    # --- Сбор изображений ---
    print(f"Поиск изображений в {input_dir} ...")
    files = find_images(input_dir)
    if not files:
        raise SystemExit(f"В {input_dir} не найдено изображений!")
    print(f"Найдено {len(files)} изображений.")

    # Перемешиваем детерминированно и (опционально) ограничиваем количество
    rng = random.Random(args.seed)
    rng.shuffle(files)
    if args.max_images is not None:
        files = files[:args.max_images]
        print(f"Ограничено до {len(files)} изображений.")

    # --- Генератор дефектов ---
    # Конфиг с пониженной плотностью пыли (дефолт рассчитан на демо)
    cfg = DefectConfig(
        dust_count_range=(args.dust_min, args.dust_max),
    )

    # --- Генерация ---
    records = []  # (id_str, coverage)
    print("Генерация дефектов ...")
    for i, src_path in enumerate(files):
        img = load_and_resize(src_path, args.image_size)
        if img is None:
            continue

        # ВАЖНО: свой seed на каждое изображение -> воспроизводимо,
        # но при этом разные изображения получают разные дефекты.
        gen = DefectGenerator(config=cfg, seed=args.seed + i)
        corrupted, mask = gen.apply_random_defects(img)

        coverage = float((mask > 0).mean())
        id_str = f"{i:05d}"

        img.save(clean_dir / f"{id_str}.png")
        Image.fromarray(corrupted).save(corrupted_dir / f"{id_str}.png")
        Image.fromarray(mask).save(mask_dir / f"{id_str}.png")

        records.append((id_str, coverage))

        if (i + 1) % 500 == 0:
            print(f"  обработано {i + 1}/{len(files)}")

    print(f"Готово: {len(records)} троек сохранено.")

    # --- Разбиение на train/val/test ---
    coverages = [c for _, c in records]
    splits = assign_splits(
        coverages, seed=args.seed,
        val_ratio=args.val_ratio, test_ratio=args.test_ratio,
    )

    # --- Запись манифеста ---
    manifest_path = args.output_dir / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "defect_coverage"])
        for (id_str, coverage), split in zip(records, splits):
            writer.writerow([id_str, split, f"{coverage:.6f}"])

    # --- Сводка ---
    from collections import Counter
    split_counts = Counter(splits)
    mean_cov = float(np.mean(coverages))
    print("\n=== Сводка ===")
    print(f"Всего примеров:     {len(records)}")
    print(f"  train:            {split_counts['train']}")
    print(f"  val:              {split_counts['val']}")
    print(f"  test:             {split_counts['test']}")
    print(f"Среднее покрытие дефектами: {mean_cov * 100:.2f}%")
    print(f"Манифест:           {manifest_path}")
    print(f"Датасет:            {args.output_dir}")


if __name__ == "__main__":
    main()
