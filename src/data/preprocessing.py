"""
Preprocessing module for MRI datasets
Handles normalization, resampling, and dataset splitting
"""

from typing import Tuple
import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import json
from src.data.dataset import create_dataset_splits


def preprocess_volume(volume, target_size=(64, 128, 128), normalize=True):
    """
    Preprocess a single volume
    
    Args:
        volume: Input 3D volume
        target_size: Target dimensions
        normalize: Whether to normalize intensity
    """
    import SimpleITK as sitk
    
    # Convert to float32
    volume = volume.astype(np.float32)
    
    # Normalize intensity
    if normalize:
        p1, p99 = np.percentile(volume, [1, 99])
        volume = np.clip(volume, p1, p99)
        
        if volume.max() > volume.min():
            volume = (volume - volume.min()) / (volume.max() - volume.min())
    
    # Resize if needed
    if volume.shape != target_size:
        img = sitk.GetImageFromArray(volume)
        
        original_size = img.GetSize()
        original_spacing = img.GetSpacing()
        
        target_size_itk = target_size[::-1]
        new_spacing = [
            (orig_sz - 1) * orig_sp / (tgt_sz - 1)
            for orig_sz, orig_sp, tgt_sz in zip(original_size, original_spacing, target_size_itk)
        ]
        
        resampler = sitk.ResampleImageFilter()
        resampler.SetSize(target_size_itk)
        resampler.SetOutputSpacing(new_spacing)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetOutputDirection(img.GetDirection())
        resampler.SetOutputOrigin(img.GetOrigin())
        
        resampled = resampler.Execute(img)
        volume = sitk.GetArrayFromImage(resampled)
    
    return volume


def preprocess_dataset(
    input_dir: str,
    output_dir: str,
    target_size: Tuple[int, int, int] = (64, 128, 128)
):
    """
    Preprocess an entire dataset
    
    Args:
        input_dir: Input directory containing raw data
        output_dir: Output directory for preprocessed data
        target_size: Target volume size
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Preprocessing dataset from {input_dir} to {output_dir}")
    
    # Find all NIfTI files
    image_files = list(input_dir.rglob('*.nii*'))
    
    print(f"Found {len(image_files)} files to preprocess")
    
    for img_file in tqdm(image_files, desc="Preprocessing"):
        try:
            # Load volume
            img = nib.load(img_file)
            volume = img.get_fdata()
            
            # Preprocess
            volume = preprocess_volume(volume, target_size=target_size)
            
            # Create output path maintaining directory structure
            rel_path = img_file.relative_to(input_dir)
            out_path = output_dir / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save preprocessed volume
            out_img = nib.Nifti1Image(volume, affine=img.affine)
            nib.save(out_img, out_path)
            
            # Copy label file if exists
            label_file = img_file.parent / 'label.txt'
            if label_file.exists():
                import shutil
                shutil.copy(label_file, out_path.parent / 'label.txt')
        
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
    
    print(f"✓ Preprocessing complete. Output: {output_dir}")


def preprocess_all_datasets(dataset='all'):
    """
    Preprocess all datasets
    
    Args:
        dataset: Which dataset to preprocess ('raw', 'duke', 'augmented', 'all')
    """
    print("\n" + "="*70)
    print("PREPROCESSING DATASETS")
    print("="*70 + "\n")
    
    datasets_to_process = []
    
    if dataset == 'all' or dataset == 'raw':
        datasets_to_process.append(('dataset/raw', 'dataset/preprocessed/raw'))
    
    if dataset == 'all' or dataset == 'duke':
        datasets_to_process.append(('dataset/duke', 'dataset/preprocessed/duke'))
    
    if dataset == 'all' or dataset == 'augmented':
        datasets_to_process.append(('dataset/augmented', 'dataset/preprocessed/augmented'))
    
    for input_dir, output_dir in datasets_to_process:
        if not Path(input_dir).exists():
            print(f"⚠ Skipping {input_dir} (not found)")
            continue
        
        print(f"\nPreprocessing {input_dir}...")
        preprocess_dataset(input_dir, output_dir)
        
        # Create train/val/test splits
        print(f"Creating dataset splits for {output_dir}...")
        try:
            create_dataset_splits(
                data_dir=output_dir,
                train_ratio=0.7,
                val_ratio=0.15,
                test_ratio=0.15
            )
        except Exception as e:
            print(f"Warning: Could not create splits: {e}")
    
    print("\n" + "="*70)
    print("PREPROCESSING COMPLETE")
    print("="*70 + "\n")


def analyze_dataset_statistics(data_dir: str):
    """Analyze and print dataset statistics"""
    from src.data.dataset import BreastMRIDataset
    
    print(f"\nAnalyzing dataset: {data_dir}")
    
    for mode in ['train', 'val', 'test']:
        try:
            dataset = BreastMRIDataset(data_dir=data_dir, mode=mode)
            
            if len(dataset) == 0:
                continue
            
            print(f"\n{mode.upper()} SET:")
            print(f"  Samples: {len(dataset)}")
            
            # Collect statistics
            labels = []
            for i in range(len(dataset)):
                sample = dataset[i]
                labels.append(sample['label'].item())
            
            benign_count = labels.count(0)
            malignant_count = labels.count(1)
            
            print(f"  Benign: {benign_count} ({benign_count/len(labels)*100:.1f}%)")
            print(f"  Malignant: {malignant_count} ({malignant_count/len(labels)*100:.1f}%)")
            
        except Exception as e:
            print(f"  Could not analyze {mode} set: {e}")


if __name__ == "__main__":
    # [TODO] preprocess all datasets
    preprocess_all_datasets('all')
    
    # Analyze statistics
    analyze_dataset_statistics('dataset/preprocessed/duke')
