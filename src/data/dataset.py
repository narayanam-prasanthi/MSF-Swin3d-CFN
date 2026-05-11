"""
Dataset classes for breast cancer MRI data
Supports DICOM, NIfTI formats
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
import pydicom
from pathlib import Path
import SimpleITK as sitk
from typing import Tuple, Optional, List
import json


class BreastMRIDataset(Dataset):
    """
    Dataset for breast MRI scans
    Supports both classification and segmentation tasks
    """
    def __init__(
        self,
        data_dir: str,
        mode: str = 'train',
        transform=None,
        target_size: Tuple[int, int, int] = (64, 128, 128),
        cache_data: bool = False,
        use_segmentation: bool = True
    ):
        """
        Args:
            data_dir: Root directory containing the dataset
            mode: 'train', 'val', or 'test'
            transform: Augmentation transforms
            target_size: Target volume size (D, H, W)
            cache_data: Whether to cache data in memory
            use_segmentation: Whether to load segmentation masks
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.transform = transform
        self.target_size = target_size
        self.cache_data = cache_data
        self.use_segmentation = use_segmentation
        
        # Load dataset index
        self.samples = self._load_dataset_index()
        
        # Cache
        if cache_data:
            self.cache = {}
            self._cache_all_data()
    
    def _load_dataset_index(self) -> List[dict]:
        """Load dataset index from JSON or scan directory"""
        index_file = self.data_dir / f'{self.mode}_index.json'
        
        if index_file.exists():
            with open(index_file, 'r') as f:
                return json.load(f)
        else:
            # Scan directory
            return self._scan_directory()
    
    def _scan_directory(self) -> List[dict]:
        """Scan directory for data files"""
        samples = []
        
        # Look for patient folders
        patient_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        
        for patient_dir in patient_dirs:
            # Look for image files
            image_files = list(patient_dir.glob('*.nii.gz')) + \
                         list(patient_dir.glob('*.nii')) + \
                         list(patient_dir.glob('*.dcm'))
            
            for img_file in image_files:
                sample = {
                    'image_path': str(img_file),
                    'patient_id': patient_dir.name,
                    'side': 'L' if '_L' in img_file.stem else 'R',
                }
                
                # Look for corresponding mask
                if self.use_segmentation:
                    mask_path = img_file.parent / f"{img_file.stem}_mask{img_file.suffix}"
                    if mask_path.exists():
                        sample['mask_path'] = str(mask_path)
                
                # Look for label file
                label_file = patient_dir / 'label.txt'
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        sample['label'] = int(f.read().strip())
                else:
                    # Default to 0 (benign) if no label
                    sample['label'] = 0
                
                samples.append(sample)
        
        return samples
    
    def _load_nifti(self, path: str) -> np.ndarray:
        """Load NIfTI file"""
        img = nib.load(path)
        data = img.get_fdata()
        return data.astype(np.float32)
    
    def _load_dicom_series(self, path: str) -> np.ndarray:
        """Load DICOM series"""
        reader = sitk.ImageSeriesReader()
        dicom_names = reader.GetGDCMSeriesFileNames(str(Path(path).parent))
        reader.SetFileNames(dicom_names)
        image = reader.Execute()
        data = sitk.GetArrayFromImage(image)
        return data.astype(np.float32)
    
    def _load_volume(self, path: str) -> np.ndarray:
        """Load volume from file"""
        path = Path(path)
        
        if path.suffix in ['.nii', '.gz']:
            return self._load_nifti(str(path))
        elif path.suffix == '.dcm':
            return self._load_dicom_series(str(path))
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
    
    def _normalize(self, volume: np.ndarray) -> np.ndarray:
        """Normalize volume to [0, 1]"""
        volume = volume.astype(np.float32)
        
        # Clip outliers
        p1, p99 = np.percentile(volume, [1, 99])
        volume = np.clip(volume, p1, p99)
        
        # Normalize
        if volume.max() > volume.min():
            volume = (volume - volume.min()) / (volume.max() - volume.min())
        
        return volume
    
    def _resize_volume(self, volume: np.ndarray) -> np.ndarray:
        """Resize volume to target size"""
        if volume.shape == self.target_size:
            return volume
        
        # Use SimpleITK for high-quality resampling
        img = sitk.GetImageFromArray(volume)
        
        original_size = img.GetSize()
        original_spacing = img.GetSpacing()
        
        target_size = self.target_size[::-1]  # ITK uses (W, H, D)
        new_spacing = [
            (orig_sz - 1) * orig_sp / (tgt_sz - 1)
            for orig_sz, orig_sp, tgt_sz in zip(original_size, original_spacing, target_size)
        ]
        
        resampler = sitk.ResampleImageFilter()
        resampler.SetSize(target_size)
        resampler.SetOutputSpacing(new_spacing)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetOutputDirection(img.GetDirection())
        resampler.SetOutputOrigin(img.GetOrigin())
        
        resampled = resampler.Execute(img)
        resampled_array = sitk.GetArrayFromImage(resampled)
        
        return resampled_array
    
    def _cache_all_data(self):
        """Cache all data in memory"""
        print(f"Caching {len(self.samples)} samples...")
        for idx in range(len(self.samples)):
            self.cache[idx] = self._load_sample(idx)
        print("Caching complete!")
    
    def _load_sample(self, idx: int) -> dict:
        """Load a single sample"""
        sample_info = self.samples[idx]
        
        # Load image
        volume = self._load_volume(sample_info['image_path'])
        volume = self._normalize(volume)
        volume = self._resize_volume(volume)
        
        # Add channel dimension
        volume = volume[np.newaxis, ...]  # (1, D, H, W)
        
        sample = {
            'image': torch.from_numpy(volume).float(),
            'label': torch.tensor(sample_info['label'], dtype=torch.long),
            'patient_id': sample_info['patient_id'],
            'side': sample_info['side']
        }
        
        # Load mask if available
        if self.use_segmentation and 'mask_path' in sample_info:
            mask = self._load_volume(sample_info['mask_path'])
            mask = self._resize_volume(mask)
            mask = (mask > 0.5).astype(np.float32)
            sample['mask'] = torch.from_numpy(mask).float()
        else:
            # Create dummy mask
            sample['mask'] = torch.zeros_like(sample['image'][0])
        
        return sample
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict:
        if self.cache_data and idx in self.cache:
            sample = self.cache[idx]
        else:
            sample = self._load_sample(idx)
        
        # Apply transforms
        if self.transform is not None:
            sample = self.transform(sample)
        
        return sample


class DukeBreastMRIDataset(BreastMRIDataset):
    """Dataset for Duke Breast Cancer MRI"""
    def __init__(self, data_dir: str, **kwargs):
        super().__init__(data_dir, **kwargs)
        self.dataset_name = "Duke-Breast-Cancer-MRI"


class AugmentedDataset(BreastMRIDataset):
    """Dataset for augmented samples"""
    def __init__(self, data_dir: str, **kwargs):
        super().__init__(data_dir, **kwargs)
        self.dataset_name = "Augmented-10K"


def create_dataset_splits(
    data_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    """
    Create train/val/test splits and save index files
    """
    from sklearn.model_selection import train_test_split
    
    # Load all samples
    dataset = BreastMRIDataset(data_dir, mode='train')
    samples = dataset.samples
    
    # Split by patient to avoid data leakage
    patient_ids = list(set([s['patient_id'] for s in samples]))
    
    # Train/temp split
    train_patients, temp_patients = train_test_split(
        patient_ids,
        test_size=(val_ratio + test_ratio),
        random_state=seed
    )
    
    # Val/test split
    val_patients, test_patients = train_test_split(
        temp_patients,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=seed
    )
    
    # Assign samples to splits
    train_samples = [s for s in samples if s['patient_id'] in train_patients]
    val_samples = [s for s in samples if s['patient_id'] in val_patients]
    test_samples = [s for s in samples if s['patient_id'] in test_patients]
    
    # Save index files
    data_dir = Path(data_dir)
    with open(data_dir / 'train_index.json', 'w') as f:
        json.dump(train_samples, f, indent=2)
    with open(data_dir / 'val_index.json', 'w') as f:
        json.dump(val_samples, f, indent=2)
    with open(data_dir / 'test_index.json', 'w') as f:
        json.dump(test_samples, f, indent=2)
    
    print(f"Created splits:")
    print(f"  Train: {len(train_samples)} samples from {len(train_patients)} patients")
    print(f"  Val: {len(val_samples)} samples from {len(val_patients)} patients")
    print(f"  Test: {len(test_samples)} samples from {len(test_patients)} patients")


if __name__ == "__main__":
    # [TODO] test dataset loading
    dataset = BreastMRIDataset(
        data_dir='dataset/raw',
        mode='train',
        target_size=(64, 128, 128)
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Mask shape: {sample['mask'].shape}")
        print(f"Label: {sample['label']}")
        print(f"Patient ID: {sample['patient_id']}")
