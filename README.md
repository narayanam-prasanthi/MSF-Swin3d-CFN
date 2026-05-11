# Breast Cancer MRI Lesion Detection & Classification - MSF Swin3D CFN Model

<div align="center">
<img src="results/images/msf_swin3d_cfn/architecture-MSF-Swin3D-CFN.jpg" alt="MSF-Swin3D-CFN Architecture" width="100%"/>
</div>

## Models Overview

## MSF-Swin3D-CFN: Multi-Scale Feature Fusion Swin3D with Cross-scale Fusion Network

- **Purpose**: Hierarchical multi-scale feature extraction and fusion for improved volumetric representation learning
- **Enhancement**: MSF block fuses features from all Swin stages to improve contextual aggregation and fine-grained spatial learning
- **Parameters**: 90.7M (~3–5% overhead compared to baseline)
- **Trainable Parameters**: ~88M
- **Duke F1-Score**: 0.857
- **Augmented F1-Score**: 0.868

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or use make
make install
```

## Quick Start

### 1. Data Preparation

```bash
# Generate augmented dataset from 7 patients
python src/main.py --mode augment --input dataset/raw --output dataset/augmented --samples 10000

# Preprocess Duke dataset
python src/main.py --mode preprocess --dataset duke
```

### 2. Training

```bash
# Train all models (MSF enabled by default)
make train

# Train with MSF disabled (original behavior)
python src/train/train_all.py --model msf_swin3d_cfn --use_msf false
```

### 3. Testing

```bash
# Test all models
make test

# Or test individual models
python src/test/test_all.py --model swin3d_dafu --dataset duke
python src/test/test_all.py --model swin3d_dafu --dataset augmented
```

### 4. Full Pipeline

```bash
# Run complete pipeline
python src/main.py --mode all
```

## Configuration

Edit `configs/*.yaml` files to customize:

- Batch size
- Learning rate
- Number of epochs
- Data augmentation parameters
- Model architecture details

## Multi-Scale Feature Fusion (MSF) Enhancement

The Swin3D-CFN now includes an optional MSF block that fuses hierarchical features from all encoder stages:

```python
# MSF enabled (default)
model = swin3d_cfn_tiny(use_msf=True)

# MSF disabled (original behavior)
model = swin3d_cfn_tiny(use_msf=False)
```

## Dataset Information

### Raw Patient Data (7 patients)

- Format: MRI DICOM or NIfTI or 2D IMG (PNG or JPEG)
- Sides: Left (L) and Right (R) breast scans
- Location: `dataset/raw/`

### Augmented Dataset (10,000 samples)

- Generated using diffusion-based augmentation
- Includes geometric and intensity transformations
- Location: `dataset/augmented/`

### Duke-Breast-Cancer-MRI (922 patients)

- Standard validation dataset
- Download from: <https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/>
- Location: `dataset/duke/`

## Results

Expected performance metrics are documented in the analysis reports:

- Classification metrics: Accuracy, Precision, Recall, F1-Score
- Segmentation metrics: Dice, IoU, Hausdorff Distance
- ROC curves and confusion matrices in `results/plots/`

## Hardware Requirements

- **GPU**: NVIDIA A100 40GB (or equivalent)
- **RAM**: 32GB minimum
- **Storage**: 500GB for datasets and models

## Citation

If you use this code in your research, please cite:

```bibtex
@thesis{prasanthi2026msfswin3dcfn,
  title={Swin3D Models for Breast Cancer Lesion Detection and Classification},
  author={Narayanam. R S Lakshmi Prasanthi},
  year={2026},
}
```

## License

Academic use only. For commercial use, please contact the author.

## Contact

For questions or issues, please open a GitHub issue or contact: <kprasanthi2025@gmail.com>
