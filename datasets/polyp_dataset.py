"""Polyp segmentation dataset utilities."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class PolypDataset(Dataset):
    """Generic polyp segmentation dataset.

    Args:
        image_paths: List of image file paths.
        mask_paths: List of mask file paths, or None for unlabeled data.
        image_size: Square input size.
        transform_mode: One of {"labeled", "unlabeled", "test"}.
    """

    def __init__(
        self,
        image_paths: list[str],
        mask_paths: list[str] | None = None,
        image_size: int = 352,
        transform_mode: str = "labeled",
        mask_threshold: int = 127,
    ) -> None:
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.image_size = image_size
        self.transform_mode = transform_mode
        self.mask_threshold = mask_threshold

        if transform_mode == "unlabeled_dual":
            # Weak-strong augmentation: returns (weak_img, strong_img)
            self.transform = self._build_transform("unlabeled")
            self.strong_transform = get_strong_augmentation(image_size)
        else:
            self.transform = self._build_transform(transform_mode)
            self.strong_transform = None

    def _build_transform(self, mode: str) -> A.Compose:
        if mode == "labeled":
            return A.Compose(
                [
                    A.Resize(self.image_size, self.image_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.1,
                        p=0.5,
                    ),
                    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ]
            )

        if mode == "labeled_elastic":
            # Labeled transform with elastic deformation
            return A.Compose(
                [
                    A.Resize(self.image_size, self.image_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.ElasticTransform(
                        alpha=120,
                        sigma=120 * 0.05,
                        alpha_affine=120 * 0.03,
                        p=0.3,
                    ),
                    A.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.1,
                        p=0.5,
                    ),
                    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ]
            )

        if mode == "unlabeled":
            # Unlabeled weak transform; strong transform is exposed separately.
            return A.Compose(
                [
                    A.Resize(self.image_size, self.image_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ]
            )

        if mode == "test":
            return A.Compose(
                [
                    A.Resize(self.image_size, self.image_size),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ]
            )

        raise ValueError(
            f"Unsupported transform_mode='{mode}'. "
            "Expected one of: 'labeled', 'labeled_elastic', 'unlabeled', 'test'."
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))

        if self.mask_paths is not None:
            mask = np.array(Image.open(self.mask_paths[idx]).convert("L"))
            mask = (mask > self.mask_threshold).astype(np.float32)

            transformed = self.transform(image=image, mask=mask)
            image_tensor = transformed["image"]
            mask_tensor = transformed["mask"]

            if mask_tensor.ndim == 2:
                mask_tensor = mask_tensor.unsqueeze(0)

            if not torch.is_floating_point(mask_tensor):
                mask_tensor = mask_tensor.float()

            mask_tensor = (mask_tensor > 0.5).float()
            return image_tensor, mask_tensor

        # Unlabeled dual mode: return (weak_img, strong_img)
        if self.strong_transform is not None:
            weak = self.transform(image=image)["image"]
            strong = self.strong_transform(image=image)["image"]
            return {"weak": weak, "strong": strong}

        transformed = self.transform(image=image)
        return transformed["image"]


def get_strong_augmentation(image_size: int = 352) -> A.Compose:
    """Strong transform for unlabeled student branch."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.MedianBlur(blur_limit=5),
                ],
                p=0.5,
            ),
            A.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.2,
                p=0.8,
            ),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )
