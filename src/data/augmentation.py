"""
Data augmentation module
generates 10,000 samples from 7 patient scans using advanced augmentation
"""

import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import rotate, zoom, gaussian_filter
from typing import Tuple
import json
from PIL import Image
import cv2


class VolumetricAugmenter:
    """Advanced 3D volume augmentation"""
    
    def __init__(self, target_size=(64, 128, 128)):
        self.target_size = target_size
    
    def random_rotation(self, volume: np.ndarray, angles=(-15, 15)) -> np.ndarray:
        """Random 3D rotation"""
        angle_x = np.random.uniform(*angles)
        angle_y = np.random.uniform(*angles)
        angle_z = np.random.uniform(*angles)
        
        volume = rotate(volume, angle_x, axes=(1, 2), reshape=False, order=1)
        volume = rotate(volume, angle_y, axes=(0, 2), reshape=False, order=1)
        volume = rotate(volume, angle_z, axes=(0, 1), reshape=False, order=1)
        
        return volume
    
    def random_flip(self, volume: np.ndarray) -> np.ndarray:
        """Random flipping"""
        if np.random.rand() > 0.5:
            volume = np.flip(volume, axis=0)
        if np.random.rand() > 0.5:
            volume = np.flip(volume, axis=1)
        if np.random.rand() > 0.5:
            volume = np.flip(volume, axis=2)
        return volume.copy()
    
    def random_scale(self, volume: np.ndarray, scale_range=(0.9, 1.1)) -> np.ndarray:
        """Random scaling"""
        scale = np.random.uniform(*scale_range)
        scaled = zoom(volume, scale, order=1)
        
        # Crop or pad to original size
        if scale > 1:
            # Crop
            start = [(s - t) // 2 for s, t in zip(scaled.shape, volume.shape)]
            volume = scaled[
                start[0]:start[0]+volume.shape[0],
                start[1]:start[1]+volume.shape[1],
                start[2]:start[2]+volume.shape[2]
            ]
        else:
            # Pad
            pad_width = [(t - s) // 2 for s, t in zip(scaled.shape, volume.shape)]
            pad_width = [(p, t - s - p) for p, s, t in zip(pad_width, scaled.shape, volume.shape)]
            volume = np.pad(scaled, pad_width, mode='constant', constant_values=0)
        
        return volume
    
    def random_intensity_shift(self, volume: np.ndarray, shift_range=(-0.1, 0.1)) -> np.ndarray:
        """Random intensity shift"""
        shift = np.random.uniform(*shift_range)
        volume = volume + shift
        volume = np.clip(volume, 0, 1)
        return volume
    
    def random_intensity_scale(self, volume: np.ndarray, scale_range=(0.9, 1.1)) -> np.ndarray:
        """Random intensity scaling"""
        scale = np.random.uniform(*scale_range)
        volume = volume * scale
        volume = np.clip(volume, 0, 1)
        return volume
    
    def random_noise(self, volume: np.ndarray, noise_std=0.01) -> np.ndarray:
        """Add random Gaussian noise"""
        noise = np.random.normal(0, noise_std, volume.shape)
        volume = volume + noise
        volume = np.clip(volume, 0, 1)
        return volume
    
    def random_blur(self, volume: np.ndarray, sigma_range=(0.5, 1.5)) -> np.ndarray:
        """Random Gaussian blur"""
        sigma = np.random.uniform(*sigma_range)
        volume = gaussian_filter(volume, sigma=sigma)
        return volume
    
    def random_elastic_deformation(self, volume: np.ndarray, alpha=10, sigma=3) -> np.ndarray:
        """Elastic deformation"""
        from scipy.ndimage import map_coordinates
        
        shape = volume.shape
        
        # Generate random displacement fields
        dx = gaussian_filter(np.random.randn(*shape), sigma) * alpha
        dy = gaussian_filter(np.random.randn(*shape), sigma) * alpha
        dz = gaussian_filter(np.random.randn(*shape), sigma) * alpha
        
        # Create meshgrid
        x, y, z = np.meshgrid(
            np.arange(shape[0]),
            np.arange(shape[1]),
            np.arange(shape[2]),
            indexing='ij'
        )
        
        # Apply displacement
        indices = (
            np.clip(x + dx, 0, shape[0] - 1),
            np.clip(y + dy, 0, shape[1] - 1),
            np.clip(z + dz, 0, shape[2] - 1)
        )
        
        return map_coordinates(volume, indices, order=1)
    
    def augment(self, volume: np.ndarray, strength=1.0) -> np.ndarray:
        """
        Apply random augmentation
        strength: 0.0 (no aug) to 1.0 (full aug)
        """
        if np.random.rand() > strength:
            return volume
        
        # Apply random subset of augmentations
        augmentations = [
            (self.random_rotation, 0.7),
            (self.random_flip, 0.5),
            (self.random_scale, 0.5),
            (self.random_intensity_shift, 0.7),
            (self.random_intensity_scale, 0.7),
            (self.random_noise, 0.5),
            (self.random_blur, 0.3),
            (self.random_elastic_deformation, 0.3)
        ]
        
        for aug_func, prob in augmentations:
            if np.random.rand() < prob * strength:
                try:
                    volume = aug_func(volume)
                except:
                    pass  # Skip if augmentation fails
        
        return volume

class Image2DAugmenter:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size

    def augment(self, img: np.ndarray, strength=1.0) -> np.ndarray:
        if np.random.rand() > strength:
            return img

        h, w = img.shape[:2]

        if np.random.rand() < 0.5:
            img = np.fliplr(img)

        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        scale = np.random.uniform(0.9, 1.1)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        img = cv2.resize(img, self.target_size)

        img = img + np.random.normal(0, 0.01, img.shape)
        img = np.clip(img, 0, 1)

        return img


def generate_augmented_dataset(
    input_dir: str,
    output_dir: str,
    num_samples: int = 10000,
    target_size_3d=(64, 128, 128),
    target_size_2d=(224, 224),
    augmentation_strength: float = 0.8
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading original data...")
    samples = []

    # ---- 3D volumes ----
    for f in input_dir.rglob('*'):
        if f.suffix.lower() in ('.nii', '.gz'):
            img = nib.load(f)
            vol = img.get_fdata().astype(np.float32)

            p1, p99 = np.percentile(vol, [1, 99])
            vol = np.clip(vol, p1, p99)
            vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)

            samples.append({
                "type": "3d",
                "data": vol,
                "label": 0,
                "source": f.name
            })

    # ---- 2D images ----
    for f in input_dir.glob('*'):
        if f.suffix.lower() in ('.jpg', '.png', '.jpeg'):
            img = Image.open(f).convert('RGB')
            arr = np.asarray(img, dtype=np.float32) / 255.0
            samples.append({
                "type": "2d",
                "data": arr,
                "label": 0,
                "source": f.name
            })

    if not samples:
        raise RuntimeError("No valid 2D or 3D samples found")

    print(f"Loaded {len(samples)} source samples")

    aug3d = VolumetricAugmenter(target_size_3d)
    aug2d = Image2DAugmenter(target_size_2d)

    index = []

    for i in tqdm(range(num_samples)):
        src = samples[np.random.randint(len(samples))]

        sample_id = f"aug_{i:06d}"
        out_dir = output_dir / sample_id
        out_dir.mkdir(exist_ok=True)

        if src["type"] == "3d":
            vol = aug3d.augment(src["data"].copy(), augmentation_strength)
            if vol.shape != target_size_3d:
                vol = zoom(vol, [t / s for t, s in zip(target_size_3d, vol.shape)], order=1)

            img = nib.Nifti1Image(vol, affine=np.eye(4))
            out_path = out_dir / f"{sample_id}.nii.gz"
            nib.save(img, out_path)

        else:
            img2d = aug2d.augment(src["data"].copy(), augmentation_strength)
            out_path = out_dir / f"{sample_id}.jpg"
            Image.fromarray((img2d * 255).astype(np.uint8)).save(out_path)

        with open(out_dir / "label.txt", "w") as f:
            f.write(str(src["label"]))

        index.append({
            "id": sample_id,
            "type": src["type"],
            "path": str(out_path),
            "label": src["label"],
            "source": src["source"]
        })

    with open(output_dir / "augmented_index.json", "w") as f:
        json.dump(index, f, indent=2)

    print(f"Generated {num_samples} augmented samples")


if __name__ == "__main__":
    # [TODO] test augmentation
    generate_augmented_dataset(
        input_dir='dataset/raw',
        output_dir='dataset/augmented',
        num_samples=100,  # Test with 100 samples
        augmentation_strength=0.8
    )
