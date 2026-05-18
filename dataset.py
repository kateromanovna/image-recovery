"""
Загрузчик подготовленного датасета (троек clean / corrupted / mask).

Используется и детектором, и реставратором — поэтому вынесен в отдельный модуль.

Датасет создаётся скриптом prepare_dataset.py и имеет структуру:
    dataset/
        clean/      00000.png ...
        corrupted/  00000.png ...
        mask/       00000.png ...
        manifest.csv  (id, split, defect_coverage)

Классы:
    DefectDataset      — базовый класс, отдаёт тройку тензоров
    get_dataloaders    — удобная функция: создаёт train/val/test DataLoader'ы

Режимы (что отдавать):
    "detector"   — для детектора: возвращает (corrupted, mask)
    "restorer"   — для реставратора: возвращает (corrupted, mask, clean)
    "full"       — всё: (corrupted, mask, clean, meta)
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class DefectDataset(Dataset):
    """
    PyTorch Dataset поверх подготовленных троек.

    Args:
        root: путь к папке датасета (где лежит manifest.csv)
        split: какой split читать — "train" / "val" / "test"
        mode: что возвращать — "detector" / "restorer" / "full"
        augment: применять ли аугментации (только для train)

    Тензоры на выходе:
        изображения (corrupted, clean) — float32, [0, 1], форма (3, H, W)
        маска — float32, {0, 1}, форма (1, H, W)
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        mode: str = "detector",
        augment: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.mode = mode
        self.augment = augment

        assert mode in ("detector", "restorer", "full"), f"Неизвестный mode: {mode}"
        assert split in ("train", "val", "test"), f"Неизвестный split: {split}"

        manifest_path = self.root / "manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Не найден манифест {manifest_path}. "
                f"Сначала запустите prepare_dataset.py."
            )

        # Читаем манифест и оставляем только нужный split
        self.records = []
        with open(manifest_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] == split:
                    self.records.append(row)

        if len(self.records) == 0:
            raise ValueError(
                f"В split='{split}' нет ни одного примера. "
                f"Проверьте манифест {manifest_path}."
            )

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, path: Path) -> np.ndarray:
        """Загружает RGB-изображение как float32 [0,1], форма (H, W, 3)."""
        img = Image.open(path).convert("RGB")
        return np.asarray(img, dtype=np.float32) / 255.0

    def _load_mask(self, path: Path) -> np.ndarray:
        """Загружает маску как float32 {0,1}, форма (H, W)."""
        msk = Image.open(path).convert("L")
        arr = np.asarray(msk, dtype=np.float32) / 255.0
        # Бинаризуем на всякий случай (PNG мог сохранить промежуточные значения)
        return (arr > 0.5).astype(np.float32)

    def _augment(
        self, corrupted: np.ndarray, mask: np.ndarray, clean: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Простые аугментации, согласованные между всеми тремя массивами.

        Применяем только геометрические преобразования, которые не меняют
        природу дефектов: горизонтальное/вертикальное отражение и поворот
        на кратный 90° угол. Цветовые аугментации НЕ применяем — они могли
        бы исказить характерный вид дефектов (например, осветлить царапину).
        """
        # Горизонтальное отражение
        if np.random.rand() < 0.5:
            corrupted = corrupted[:, ::-1, :].copy()
            mask = mask[:, ::-1].copy()
            clean = clean[:, ::-1, :].copy()
        # Вертикальное отражение
        if np.random.rand() < 0.5:
            corrupted = corrupted[::-1, :, :].copy()
            mask = mask[::-1, :].copy()
            clean = clean[::-1, :, :].copy()
        # Поворот на 0/90/180/270 градусов
        k = np.random.randint(0, 4)
        if k > 0:
            corrupted = np.rot90(corrupted, k, axes=(0, 1)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()
            clean = np.rot90(clean, k, axes=(0, 1)).copy()
        return corrupted, mask, clean

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        id_str = rec["id"]
        # id в манифесте — без расширения (например "00000"), файлы — PNG
        fname = f"{id_str}.png"

        corrupted = self._load_image(self.root / "corrupted" / fname)
        mask = self._load_mask(self.root / "mask" / fname)
        clean = self._load_image(self.root / "clean" / fname)

        if self.augment:
            corrupted, mask, clean = self._augment(corrupted, mask, clean)

        # HWC -> CHW, в тензоры
        corrupted_t = torch.from_numpy(corrupted).permute(2, 0, 1).contiguous()
        clean_t = torch.from_numpy(clean).permute(2, 0, 1).contiguous()
        mask_t = torch.from_numpy(mask).unsqueeze(0).contiguous()  # (1, H, W)

        if self.mode == "detector":
            return corrupted_t, mask_t
        elif self.mode == "restorer":
            return corrupted_t, mask_t, clean_t
        else:  # "full"
            meta = {
                "id": id_str,
                "defect_coverage": float(rec["defect_coverage"]),
            }
            return corrupted_t, mask_t, clean_t, meta


def get_dataloaders(
    root: str | Path,
    mode: str = "detector",
    batch_size: int = 16,
    num_workers: int = 2,
    augment_train: bool = True,
) -> dict[str, DataLoader]:
    """
    Создаёт DataLoader'ы для train / val / test.

    Returns:
        dict с ключами "train", "val", "test"
    """
    loaders = {}
    for split in ("train", "val", "test"):
        ds = DefectDataset(
            root=root,
            split=split,
            mode=mode,
            augment=(augment_train and split == "train"),
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
    return loaders


# Проверка модуля: печатает формы и диапазоны тензоров
if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else "./dataset"
    print(f"Проверка датасета в: {root}\n")

    for mode in ("detector", "restorer", "full"):
        try:
            ds = DefectDataset(root, split="train", mode=mode, augment=True)
        except (FileNotFoundError, ValueError) as e:
            print(f"  [{mode}] не удалось: {e}")
            continue

        sample = ds[0]
        print(f"  mode='{mode}': {len(ds)} примеров в train")
        if mode == "detector":
            corrupted, mask = sample
            print(f"    corrupted: {tuple(corrupted.shape)}, "
                  f"[{corrupted.min():.3f}, {corrupted.max():.3f}]")
            print(f"    mask:      {tuple(mask.shape)}, "
                  f"уник. значения: {sorted(set(mask.flatten().tolist()))[:5]}")
        elif mode == "restorer":
            corrupted, mask, clean = sample
            print(f"    corrupted: {tuple(corrupted.shape)}")
            print(f"    mask:      {tuple(mask.shape)}")
            print(f"    clean:     {tuple(clean.shape)}")
        else:
            corrupted, mask, clean, meta = sample
            print(f"    meta: {meta}")
        print()

    print("Датасет корректен.")
