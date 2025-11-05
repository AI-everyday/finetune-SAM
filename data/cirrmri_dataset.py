import os
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
import cv2
from pathlib import Path
import pandas as pd


class CirrMRIDataset(Dataset):
    """
    Dataset for CirrMRI600+ with SAM preprocessing
    """

    def __init__(
        self,
        data_root,
        split="train",  # 'train', 'val', 'test'
        modality="T1W",  # 'T1W' or 'T2W'
        transform=None,
        target_size=1024,
        slice_range=None,  # (start_slice, end_slice) to filter edge slices
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.modality = modality
        self.transform = transform
        self.target_size = target_size
        self.slice_range = slice_range

        # Load split information
        self.split_file = self.data_root / f"{modality}_{split}.csv"
        self.cases = self._load_split()

        # Build slice index
        self.slice_index = self._build_slice_index()

    def _load_split(self):
        """Load case IDs for this split"""
        if self.split_file.exists():
            df = pd.read_csv(self.split_file)
            return df["case_id"].tolist()
        else:
            # Fallback: manual split
            all_cases = sorted(
                [
                    d.name
                    for d in (self.data_root / self.modality).iterdir()
                    if d.is_dir()
                ]
            )
            n = len(all_cases)
            if self.split == "train":
                return all_cases[: int(0.8 * n)]
            elif self.split == "val":
                return all_cases[int(0.8 * n) : int(0.9 * n)]
            else:  # test
                return all_cases[int(0.9 * n) :]

    def _build_slice_index(self):
        """
        Build index of all valid 2D slices
        Returns: List of (case_id, slice_idx) tuples
        """
        slice_index = []

        for case_id in self.cases:
            # Load NIfTI file
            img_path = (
                self.data_root / self.modality / case_id / f"{case_id}_image.nii.gz"
            )
            mask_path = (
                self.data_root / self.modality / case_id / f"{case_id}_mask.nii.gz"
            )

            if not img_path.exists() or not mask_path.exists():
                print(f"Warning: Missing files for {case_id}")
                continue

            # Get number of slices
            img = nib.load(str(img_path))
            n_slices = img.shape[2]  # Assuming axial slices

            # Filter slices
            if self.slice_range:
                start_pct, end_pct = self.slice_range
                start_idx = int(n_slices * start_pct)
                end_idx = int(n_slices * end_pct)
            else:
                start_idx, end_idx = 0, n_slices

            # Only include slices with liver mask
            mask_data = nib.load(str(mask_path)).get_fdata()
            for slice_idx in range(start_idx, end_idx):
                if mask_data[:, :, slice_idx].sum() > 100:  # Has meaningful mask
                    slice_index.append((case_id, slice_idx))

        print(
            f"{self.split} set: {len(slice_index)} slices from {len(self.cases)} cases"
        )
        return slice_index

    def __len__(self):
        return len(self.slice_index)

    def __getitem__(self, idx):
        case_id, slice_idx = self.slice_index[idx]

        # Load NIfTI files
        img_path = self.data_root / self.modality / case_id / f"{case_id}_image.nii.gz"
        mask_path = self.data_root / self.modality / case_id / f"{case_id}_mask.nii.gz"

        img_nii = nib.load(str(img_path))
        mask_nii = nib.load(str(mask_path))

        # Extract 2D slice
        image = img_nii.get_fdata()[:, :, slice_idx]
        mask = mask_nii.get_fdata()[:, :, slice_idx]

        # Preprocessing
        image, mask = self._preprocess(image, mask)

        # Convert to RGB (3 channels for SAM)
        image = self._to_rgb(image)

        # Generate bounding box prompt from mask
        bbox = self._mask_to_bbox(mask)

        return {
            "image": image,
            "mask": mask,
            "bbox": bbox,
            "case_id": case_id,
            "slice_idx": slice_idx,
            "original_size": img_nii.shape[:2],
        }

    def _preprocess(self, image, mask):
        """
        Preprocess MRI image and mask
        """
        # 1. Normalize image (MRI intensity normalization)
        image = self._normalize_mri(image)

        # 2. Resize to target size (maintain aspect ratio)
        h, w = image.shape
        scale = self.target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        # 3. Pad to square
        image = self._pad_to_square(image, self.target_size)
        mask = self._pad_to_square(mask, self.target_size)

        # 4. Convert to torch tensors
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).long()

        return image, mask

    def _normalize_mri(self, image):
        """
        Normalize MRI intensities
        Options:
        1. Min-max normalization
        2. Z-score normalization
        3. Percentile-based normalization (robust to outliers)
        """
        # Percentile-based (recommended for MRI)
        p1, p99 = np.percentile(image[image > 0], [1, 99])
        image = np.clip(image, p1, p99)
        image = (image - p1) / (p99 - p1)
        image = (image * 255).astype(np.uint8)
        return image

    def _to_rgb(self, image):
        """
        Convert grayscale MRI to 3-channel RGB
        Options:
        1. Simple replication: [img, img, img]
        2. Windowing: Different intensity windows for each channel
        3. Edge enhancement: [img, edges, gradient]
        """
        # Option 1: Simple replication (most common)
        if len(image.shape) == 2:
            image = torch.stack([image, image, image], dim=0)
        else:
            image = image.unsqueeze(0).repeat(3, 1, 1)

        return image

    def _pad_to_square(self, image, size):
        """Pad image to square"""
        h, w = image.shape[:2]
        pad_h = size - h
        pad_w = size - w

        # Pad bottom and right
        if len(image.shape) == 2:
            padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="constant")
        else:
            padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")

        return padded

    def _mask_to_bbox(self, mask):
        """
        Convert binary mask to bounding box [x1, y1, x2, y2]
        """
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()

        pos = np.where(mask > 0)
        if len(pos[0]) == 0:
            return np.array([0, 0, 0, 0])

        y_min, y_max = pos[0].min(), pos[0].max()
        x_min, x_max = pos[1].min(), pos[1].max()

        # Add small margin
        margin = 5
        y_min = max(0, y_min - margin)
        x_min = max(0, x_min - margin)
        y_max = min(mask.shape[0], y_max + margin)
        x_max = min(mask.shape[1], x_max + margin)

        return np.array([x_min, y_min, x_max, y_max])


# Collate function for batching
def collate_fn(batch):
    """
    Custom collate function for SAM training
    """
    images = torch.stack([item["image"] for item in batch])
    masks = torch.stack([item["mask"] for item in batch])
    bboxes = torch.stack([torch.from_numpy(item["bbox"]) for item in batch])

    return {
        "images": images,
        "masks": masks,
        "bboxes": bboxes,
        "case_ids": [item["case_id"] for item in batch],
        "slice_indices": [item["slice_idx"] for item in batch],
    }
