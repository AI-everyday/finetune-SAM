"""
CirrMRI600+ T1_3D Preprocessing with Saving Functionality
Preprocesses and saves the entire dataset to disk for efficient training
Updated to match SAM paper's preprocessing exactly
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
import cv2
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import json
from tqdm import tqdm
import pickle


class CirrMRI_Preprocessor:
    """
    Preprocess and save CirrMRI600+ T1_3D dataset
    Following SAM paper's preprocessing pipeline exactly
    """
    
    def __init__(
        self,
        source_root: str,
        output_root: str,
        target_size: int = 1024,
        slice_range: Optional[Tuple[float, float]] = (0.2, 0.8),
        min_mask_area: int = 100,  # Minimum liver pixels to keep slice
        check_blank_slices: bool = True  # Enable blank slice filtering
    ):
        """
        Args:
            source_root: Path to original Cirrhosis_T1_3D directory
            output_root: Path to save preprocessed data
            target_size: Target size for SAM (default 1024)
            slice_range: (start_pct, end_pct) to filter edge slices (Paper approach)
            min_mask_area: Minimum mask area to include slice (Paper approach)
            check_blank_slices: Check for blank/meaningless slices (Paper approach)
        """
        self.source_root = Path(source_root)
        self.output_root = Path(output_root)
        self.target_size = target_size
        self.slice_range = slice_range
        self.min_mask_area = min_mask_area
        self.check_blank_slices = check_blank_slices
        
        # SAM's normalization statistics (from ImageNet/SA-1B)
        self.pixel_mean = np.array([123.675, 116.28, 103.53])
        self.pixel_std = np.array([58.395, 57.12, 57.375])
        
        # Create output directories
        self.output_root.mkdir(parents=True, exist_ok=True)
        
    def preprocess_all_splits(self):
        """
        Preprocess and save all splits (train, valid, test)
        """
        splits = ['train', 'valid', 'test']
        
        print("="*70)
        print("CirrMRI600+ T1_3D Preprocessing Pipeline")
        print("="*70)
        print(f"Source: {self.source_root}")
        print(f"Output: {self.output_root}")
        print(f"Target size: {self.target_size}")
        print(f"Slice range: {self.slice_range}")
        print(f"Min mask area: {self.min_mask_area}")
        print(f"SAM normalization: mean={self.pixel_mean}, std={self.pixel_std}")
        print("="*70)
        
        for split in splits:
            print(f"\n{'='*70}")
            print(f"Processing {split.upper()} split...")
            print(f"{'='*70}")
            self.preprocess_split(split)
        
        print(f"\n{'='*70}")
        print("✓ All splits preprocessed successfully!")
        print(f"{'='*70}")
    
    def preprocess_split(self, split: str):
        """
        Preprocess and save a single split
        
        Args:
            split: 'train', 'valid', or 'test'
        """
        # Setup paths
        image_dir = self.source_root / f"{split}_images"
        mask_dir = self.source_root / f"{split}_masks"
        
        if not image_dir.exists():
            print(f"Warning: {image_dir} not found, skipping {split}")
            return
        
        # Create output directories for this split
        split_output = self.output_root / split
        images_output = split_output / 'images'
        masks_output = split_output / 'masks'
        metadata_output = split_output / 'metadata'
        
        images_output.mkdir(parents=True, exist_ok=True)
        masks_output.mkdir(parents=True, exist_ok=True)
        metadata_output.mkdir(parents=True, exist_ok=True)
        
        # Get all case IDs
        case_files = sorted(image_dir.glob("*.nii.gz"))
        case_ids = [f.stem.replace('.nii', '') for f in case_files]
        
        print(f"Found {len(case_ids)} cases")
        
        # Process each case
        slice_index = []
        total_slices = 0
        total_filtered_blank = 0
        total_filtered_small = 0
        total_in_range = 0
        
        for case_id in tqdm(case_ids, desc=f"Processing {split}"):
            img_path = image_dir / f"{case_id}.nii.gz"
            mask_path = mask_dir / f"{case_id}.nii.gz"
            
            if not img_path.exists() or not mask_path.exists():
                print(f"  Warning: Missing files for case {case_id}")
                continue
            
            try:
                # Process this case
                case_slices, stats = self._process_case(
                    case_id, 
                    img_path, 
                    mask_path,
                    images_output,
                    masks_output,
                    metadata_output
                )
                
                slice_index.extend(case_slices)
                total_slices += len(case_slices)
                total_in_range += stats['total_in_range']
                total_filtered_blank += stats['filtered_blank']
                total_filtered_small += stats['filtered_small']
                
            except Exception as e:
                print(f"  Error processing case {case_id}: {e}")
                continue
        
        # Save metadata with filtering statistics
        metadata = {
            'split': split,
            'num_cases': len(case_ids),
            'num_slices': total_slices,
            'target_size': self.target_size,
            'slice_range': self.slice_range,
            'min_mask_area': self.min_mask_area,
            'preprocessing': 'SAM paper compliant',
            'interpolation': 'nearest-neighbor',
            'normalization': {
                'mean': self.pixel_mean.tolist(),
                'std': self.pixel_std.tolist()
            },
            'filtering_stats': {
                'total_in_range': total_in_range,
                'kept_slices': total_slices,
                'filtered_blank': total_filtered_blank,
                'filtered_small': total_filtered_small,
                'keep_rate': f"{total_slices/total_in_range*100:.1f}%" if total_in_range > 0 else "N/A"
            }
        }
        
        metadata_path = split_output / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✓ {split} complete: {total_slices} slices from {len(case_ids)} cases")
        print(f"  Saved to: {split_output}")
        print(f"\n✓ {split} complete:")
        print(f"  Total slices in range: {total_in_range}")
        print(f"  Kept: {total_slices}")
        print(f"  Filtered (blank): {total_filtered_blank}")
        print(f"  Filtered (small): {total_filtered_small}")
        print(f"  Keep rate: {total_slices/total_in_range*100:.1f}%")
    
    def _process_case(
        self,
        case_id: str,
        img_path: Path,
        mask_path: Path,
        images_output: Path,
        masks_output: Path,
        metadata_output: Path
    ) -> List[Dict]:
        """
        Process a single case (3D volume) and save all valid slices
        
        Returns:
            List of slice metadata dictionaries
        """
        # Load NIfTI volumes
        img_nii = nib.load(str(img_path))
        mask_nii = nib.load(str(mask_path))
        
        img_data = img_nii.get_fdata()
        mask_data = mask_nii.get_fdata()
        
        # Get number of slices
        n_slices = img_data.shape[2]
        
        # Determine slice range (helps exclude edge slices)
        if self.slice_range:
            start_pct, end_pct = self.slice_range
            start_idx = int(n_slices * start_pct)
            end_idx = int(n_slices * end_pct)
        else:
            start_idx, end_idx = 0, n_slices
        
        # Process each slice
        case_slice_index = []
        skipped_blank = 0
        skipped_small = 0
        
        for slice_idx in range(start_idx, end_idx):
            # Extract 2D slice
            image_slice = img_data[:, :, slice_idx]
            mask_slice = mask_data[:, :, slice_idx]
            
            # === ENHANCED BLANK SLICE FILTERING (Following Paper) ===
            
            # 1. Check for completely blank slices (no liver at all)
            if not self._is_valid_slice(image_slice, mask_slice):
                skipped_blank += 1
                continue
            
            # 2. Check for minimal liver content (too small to be meaningful)
            mask_area = mask_slice.sum()
            if mask_area < self.min_mask_area:
                skipped_small += 1
                continue
            
            # Store original size
            original_size = image_slice.shape
            
            # Preprocess
            image_processed, mask_processed = self._preprocess_slice(
                image_slice, 
                mask_slice
            )
            
            # Generate bbox
            bbox = self._mask_to_bbox(mask_processed)
            
            # Create filename: {case_id}_slice{slice_idx:03d}
            slice_name = f"{case_id}_slice{slice_idx:03d}"
            
            # Save image (as numpy array, 3 channels)
            image_save_path = images_output / f"{slice_name}.npy"
            np.save(image_save_path, image_processed.numpy())
            
            # Save mask (as numpy array)
            mask_save_path = masks_output / f"{slice_name}.npy"
            np.save(mask_save_path, mask_processed.numpy())
            
            # Save metadata
            metadata = {
                'case_id': case_id,
                'slice_idx': slice_idx,
                'original_size': original_size,
                'bbox': bbox.tolist(),
                'mask_area': int(mask_area),
                'image_file': f"images/{slice_name}.npy",
                'mask_file': f"masks/{slice_name}.npy"
            }
            
            metadata_save_path = metadata_output / f"{slice_name}.json"
            with open(metadata_save_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            case_slice_index.append(metadata)
        
        # Report filtering statistics
        total_in_range = end_idx - start_idx
        kept = len(case_slice_index)
        if skipped_blank > 0 or skipped_small > 0:
            print(f"  {case_id}: Kept {kept}/{total_in_range} slices "
                f"(blank: {skipped_blank}, small: {skipped_small})")
            
        # Prepare statistics
        stats = {
            'total_in_range': end_idx - start_idx,
            'filtered_blank': skipped_blank,
            'filtered_small': skipped_small,
            'kept': len(case_slice_index)
        }
        
        return case_slice_index, stats

    def _is_valid_slice(
        self, 
        image: np.ndarray, 
        mask: np.ndarray
    ) -> bool:
        """
        Check if slice is valid (not blank/meaningless)
        
        Paper (Section 3): "We remove blank slices (slices containing 
        no vessels) from the data to exclude meaningless slices and 
        minimize resource consumption."
        
        For liver segmentation, this means:
        - Remove slices with no liver tissue
        - Remove completely blank image slices
        - Remove slices with insufficient content
        
        Args:
            image: 2D image slice (H, W)
            mask: 2D mask slice (H, W)
        
        Returns:
            True if slice is valid, False if should be excluded
        """
        if not self.check_blank_slices:
            return True  # Skip checking if disabled
        
        # Check 1: Mask must have liver tissue
        # Paper: "remove blank slices (slices containing no vessels)"
        # For liver: "remove slices containing no liver"
        if mask.sum() == 0:
            return False
        
        # Check 2: Image must have meaningful content
        # Blank medical images are often all zeros or near-zero
        non_zero_pixels = np.count_nonzero(image)
        total_pixels = image.size
        
        # If less than 1% non-zero, likely a blank/corrupted slice
        if non_zero_pixels < (total_pixels * 0.01):
            return False
        
        # Check 3: Image must have intensity variation
        # Completely uniform slices are meaningless
        if image.std() < 1.0:
            return False
        
        # Check 4: Mask must have reasonable spatial extent
        # A single pixel mask is likely noise/artifact
        unique_mask_pixels = np.count_nonzero(mask)
        if unique_mask_pixels < 10:  # Less than 10 pixels
            return False
        
        return True
    
    def _preprocess_slice(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Preprocess a single 2D slice following SAM paper exactly
        
        Paper's preprocessing (Section 3):
        1. Normalize pixel values to 0-255
        2. Resize to 1024×1024 using nearest-neighbor interpolation
        3. Repeat grayscale to 3 channels (RGB)
        4. Normalize with SAM's mean/std
        
        Args:
            image: 2D numpy array (H, W)
            mask: 2D numpy array (H, W)
        
        Returns:
            image: torch tensor (3, 1024, 1024) - normalized RGB
            mask: torch tensor (1024, 1024)
        """
        # Step 1: Normalize to [0, 255]
        image = self._normalize_to_255(image)
        
        # Step 2: Resize to 1024×1024 using nearest-neighbor (EXACTLY as paper)
        image_resized = cv2.resize(
            image, 
            (self.target_size, self.target_size), 
            interpolation=cv2.INTER_NEAREST
        )
        
        mask_resized = cv2.resize(
            mask, 
            (self.target_size, self.target_size), 
            interpolation=cv2.INTER_NEAREST
        )
        
        # Step 3: Convert to RGB (repeat grayscale across 3 channels)
        image_rgb = np.stack([image_resized] * 3, axis=-1)  # (1024, 1024, 3)
        
        # Step 4: Normalize with SAM's statistics
        image_normalized = (image_rgb - self.pixel_mean) / self.pixel_std
        
        # Step 5: Convert to tensors
        image_tensor = torch.from_numpy(image_normalized).float()
        mask_tensor = torch.from_numpy(mask_resized).long()
        
        # Step 6: Rearrange to (C, H, W) format
        image_tensor = image_tensor.permute(2, 0, 1)  # (3, 1024, 1024)
        
        return image_tensor, mask_tensor
    
    def _normalize_to_255(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize MRI image to [0, 255] range
        Following paper's approach
        """
        # Handle zero images
        non_zero = image[image > 0]
        
        if len(non_zero) == 0:
            return np.zeros_like(image, dtype=np.uint8)
        
        # Percentile-based normalization (robust to outliers)
        p1, p99 = np.percentile(non_zero, [1, 99])
        image_clipped = np.clip(image, p1, p99)
        
        # Normalize to [0, 255]
        image_normalized = (image_clipped - p1) / (p99 - p1 + 1e-8)
        image_255 = (image_normalized * 255).astype(np.uint8)
        
        return image_255
    
    def _mask_to_bbox(self, mask: torch.Tensor) -> np.ndarray:
        """Convert mask to bounding box [x_min, y_min, x_max, y_max]"""
        mask_np = mask.numpy() if isinstance(mask, torch.Tensor) else mask
        
        pos = np.where(mask_np > 0)
        
        if len(pos[0]) == 0:
            return np.array([0, 0, 0, 0], dtype=np.float32)
        
        y_min, y_max = pos[0].min(), pos[0].max()
        x_min, x_max = pos[1].min(), pos[1].max()
        
        # Add small margin
        margin = 5
        h, w = mask_np.shape
        y_min = max(0, y_min - margin)
        x_min = max(0, x_min - margin)
        y_max = min(h - 1, y_max + margin)
        x_max = min(w - 1, x_max + margin)
        
        return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


class CirrMRI_T1_3D_Preprocessed_Dataset(Dataset):
    """
    Dataset that loads preprocessed and saved CirrMRI data
    Much faster than loading NIfTI files on-the-fly
    """
    
    def __init__(
        self,
        preprocessed_root: str,
        split: str = 'train',
        transform=None
    ):
        """
        Args:
            preprocessed_root: Path to preprocessed data directory
            split: 'train', 'valid', or 'test'
            transform: Optional transforms
        """
        self.preprocessed_root = Path(preprocessed_root)
        self.split = split
        self.transform = transform
        
        self.split_dir = self.preprocessed_root / split
        
        # Load slice index
        index_path = self.split_dir / 'slice_index.json'
        if not index_path.exists():
            raise FileNotFoundError(
                f"Slice index not found: {index_path}\n"
                f"Please run preprocessing first!"
            )
        
        with open(index_path, 'r') as f:
            self.slice_index = json.load(f)
        
        # Load metadata
        metadata_path = self.split_dir / 'metadata.json'
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        print(f"[{split}] Loaded {len(self.slice_index)} preprocessed slices")
    
    def __len__(self) -> int:
        return len(self.slice_index)
    
    def __getitem__(self, idx: int) -> Dict:
        slice_info = self.slice_index[idx]
        
        # Load preprocessed image and mask
        image_path = self.split_dir / slice_info['image_file']
        mask_path = self.split_dir / slice_info['mask_file']
        
        image = torch.from_numpy(np.load(image_path))  # (3, 1024, 1024)
        mask = torch.from_numpy(np.load(mask_path))    # (1024, 1024)
        
        # Get bbox from metadata
        bbox = np.array(slice_info['bbox'], dtype=np.float32)
        
        # Apply transforms if any
        if self.transform:
            # Convert to numpy for transforms
            image_np = image.numpy().transpose(1, 2, 0)  # (H, W, 3)
            mask_np = mask.numpy()
            
            transformed = self.transform(image=image_np, mask=mask_np)
            
            # Convert back
            image = torch.from_numpy(transformed['image'].transpose(2, 0, 1))
            mask = torch.from_numpy(transformed['mask'])
        
        return {
            'image': image,
            'mask': mask,
            'bbox': bbox,
            'case_id': slice_info['case_id'],
            'slice_idx': slice_info['slice_idx'],
            'original_size': tuple(slice_info['original_size'])
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Custom collate function for batching"""
    images = torch.stack([item['image'] for item in batch])
    masks = torch.stack([item['mask'] for item in batch])
    bboxes = torch.stack([torch.from_numpy(item['bbox']) for item in batch])
    
    return {
        'images': images,
        'masks': masks,
        'bboxes': bboxes,
        'case_ids': [item['case_id'] for item in batch],
        'slice_indices': [item['slice_idx'] for item in batch],
        'original_sizes': [item['original_size'] for item in batch]
    }


def verify_preprocessed_data(preprocessed_root: str):
    """
    Verify preprocessed data integrity
    """
    preprocessed_root = Path(preprocessed_root)
    
    print("="*70)
    print("Verifying Preprocessed Data")
    print("="*70)
    
    splits = ['train', 'valid', 'test']
    
    for split in splits:
        split_dir = preprocessed_root / split
        
        if not split_dir.exists():
            print(f"[{split}] Directory not found: {split_dir}")
            continue
        
        # Load metadata
        metadata_path = split_dir / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            print(f"\n[{split.upper()}]")
            print(f"  Cases: {metadata['num_cases']}")
            print(f"  Slices: {metadata['num_slices']}")
            print(f"  Target size: {metadata['target_size']}")
            print(f"  Preprocessing: {metadata.get('preprocessing', 'N/A')}")
            print(f"  Interpolation: {metadata.get('interpolation', 'N/A')}")
            
            # Check files exist
            index_path = split_dir / 'slice_index.json'
            if index_path.exists():
                with open(index_path, 'r') as f:
                    slice_index = json.load(f)
                
                # Verify first file exists
                if len(slice_index) > 0:
                    first_slice = slice_index[0]
                    img_path = split_dir / first_slice['image_file']
                    mask_path = split_dir / first_slice['mask_file']
                    
                    if img_path.exists() and mask_path.exists():
                        print(f"  ✓ Files verified")
                        
                        # Load and check shapes
                        img = np.load(img_path)
                        mask = np.load(mask_path)
                        print(f"  Image shape: {img.shape}")
                        print(f"  Mask shape: {mask.shape}")
                        
                        # Verify normalization
                        print(f"  Image range: [{img.min():.2f}, {img.max():.2f}]")
                        print(f"  Mask unique values: {np.unique(mask)}")
                    else:
                        print(f"  ✗ Files missing!")
        else:
            print(f"[{split}] Metadata not found")
    
    print("\n" + "="*70)


# Main execution
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess CirrMRI600+ T1_3D dataset')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to original Cirrhosis_T1_3D directory')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save preprocessed data')
    parser.add_argument('--target_size', type=int, default=1024,
                       help='Target size for SAM')
    parser.add_argument('--slice_range_start', type=float, default=0.2,
                       help='Start percentage for slice range')
    parser.add_argument('--slice_range_end', type=float, default=0.8,
                       help='End percentage for slice range')
    parser.add_argument('--min_mask_area', type=int, default=100,
                       help='Minimum mask area to include slice')
    parser.add_argument('--verify', action='store_true',
                       help='Verify preprocessed data instead of preprocessing')
    
    args = parser.parse_args()
    
    if args.verify:
        # Verify existing preprocessed data
        verify_preprocessed_data(args.output)
    else:
        # Run preprocessing
        preprocessor = CirrMRI_Preprocessor(
            source_root=args.source,
            output_root=args.output,
            target_size=args.target_size,
            slice_range=(args.slice_range_start, args.slice_range_end),
            min_mask_area=args.min_mask_area
        )
        
        preprocessor.preprocess_all_splits()
        
        # Verify after preprocessing
        print("\nVerifying preprocessed data...")
        verify_preprocessed_data(args.output)