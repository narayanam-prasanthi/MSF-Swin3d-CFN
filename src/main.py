"""
main entry point for the Breast Cancer MRI Detection project
handles training, testing, augmentation, and preprocessing
"""

import argparse
import os
import sys
from pathlib import Path
import torch
import yaml

# add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import create_dataset_splits
from src.data.augmentation import generate_augmented_dataset
from src.data.preprocessing import preprocess_all_datasets
from src.train.train_all import train_model
from src.test.test_all import test_model
from src.utils.visualization import create_result_plots


def parse_args():
    parser = argparse.ArgumentParser(
        description='Breast Cancer MRI Lesion Detection'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['augment', 'preprocess', 'train', 'test', 'all', 'verify'],
        help='Operation mode'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        choices=['msf_swin3d_cfn', 'swin3d_cfn_decoder', 'swin3d_dafu', 'all'],
        default='swin3d_dafu',
        help='Model to use'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['raw', 'augmented', 'duke', 'all'],
        default='all',
        help='Dataset to use'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config file'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='dataset/raw',
        help='Input directory for augmentation'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='dataset/augmented',
        help='Output directory for augmentation'
    )
    
    parser.add_argument(
        '--samples',
        type=int,
        default=10000,
        help='Number of augmented samples to generate'
    )
    
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick test mode'
    )
    
    parser.add_argument(
        '--gpu',
        type=int,
        default=0,
        help='GPU device ID'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Batch size'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='Learning rate'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint'
    )
    
    return parser.parse_args()


def verify_installation():
    """Verify that all dependencies are installed correctly"""
    print("=" * 70)
    print("VERIFYING INSTALLATION")
    print("=" * 70)
    
    # Check Python version
    import sys
    print(f"\n✓ Python version: {sys.version}")
    
    # Check PyTorch
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU device: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"✗ PyTorch not installed: {e}")
        return False
    
    # Check other key dependencies
    dependencies = [
        'numpy', 'pandas', 'sklearn', 'nibabel', 'pydicom',
        'SimpleITK', 'matplotlib', 'seaborn', 'tqdm', 'yaml'
    ]
    
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"✓ {dep} installed")
        except ImportError:
            print(f"✗ {dep} not installed")
            return False
    
    # Check directory structure
    print("\nChecking directory structure...")
    required_dirs = [
        'dataset/raw',
        'dataset/augmented',
        'dataset/duke',
        'models',
        'results/logs',
        'results/checkpoints',
        'configs'
    ]
    
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✓ {dir_path} exists")
        else:
            print(f"✗ {dir_path} missing - creating...")
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETE")
    print("=" * 70)
    return True


def run_augmentation(args):
    """Generate augmented dataset"""
    print("=" * 70)
    print(f"GENERATING AUGMENTED DATASET")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Target samples: {args.samples}")
    print("=" * 70)
    
    generate_augmented_dataset(
        input_dir=args.input,
        output_dir=args.output,
        num_samples=args.samples
    )
    
    print("\nAugmentation complete!")


def run_preprocessing(args):
    """Preprocess datasets"""
    print("=" * 70)
    print(f"PREPROCESSING DATASETS: {args.dataset}")
    print("=" * 70)
    
    preprocess_all_datasets(dataset=args.dataset)
    
    print("\nPreprocessing complete!")


def run_training(args):
    """Train model(s)"""
    print("=" * 70)
    print(f"TRAINING MODEL: {args.model}")
    print(f"Dataset: {args.dataset}")
    print("=" * 70)
    
    # Set device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config
    if args.config is None:
        args.config = f'configs/{args.model}.yaml'
    
    if Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        print(f"Config file not found: {args.config}")
        print("Using default configuration")
        config = {
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'lr': args.lr
        }
    
    # Override with command line args
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.epochs:
        config['epochs'] = args.epochs
    if args.lr:
        config['lr'] = args.lr
    
    # Train single model or all models
    if args.model == 'all':
        models = ['msf_swin3d_cfn', 'swin3d_cfn_decoder', 'swin3d_dafu']
        for model_name in models:
            print(f"\n\nTraining {model_name}...")
            train_model(
                model_name=model_name,
                config=config,
                dataset=args.dataset,
                device=device
            )
    else:
        train_model(
            model_name=args.model,
            config=config,
            dataset=args.dataset,
            device=device
        )
    
    print("\nTraining complete!")


def run_testing(args):
    """Test model(s)"""
    print("=" * 70)
    print(f"TESTING MODEL: {args.model}")
    print(f"Dataset: {args.dataset}")
    print("=" * 70)
    
    # Set device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Test single model or all models
    if args.model == 'all':
        models = ['msf_swin3d_cfn', 'swin3d_cfn_decoder', 'swin3d_dafu']
        for model_name in models:
            print(f"\n\nTesting {model_name}...")
            test_model(
                model_name=model_name,
                dataset=args.dataset,
                checkpoint=args.checkpoint,
                device=device
            )
    else:
        test_model(
            model_name=args.model,
            dataset=args.dataset,
            checkpoint=args.checkpoint,
            device=device
        )
    
    print("\nTesting complete!")
    print("\nGenerating result plots...")
    create_result_plots()


def run_all(args):
    """Run complete pipeline"""
    print("=" * 70)
    print("RUNNING COMPLETE PIPELINE")
    print("=" * 70)
    
    # 1. Verify installation
    if not verify_installation():
        print("Installation verification failed!")
        return
    
    # 2. Generate augmented dataset
    print("\n\nStep 1/5: Generating augmented dataset...")
    run_augmentation(args)
    
    # 3. Preprocess datasets
    print("\n\nStep 2/5: Preprocessing datasets...")
    args.dataset = 'all'
    run_preprocessing(args)
    
    # 4. Train models
    print("\n\nStep 3/5: Training models...")
    args.model = 'all'
    run_training(args)
    
    # 5. Test models
    print("\n\nStep 4/5: Testing models...")
    run_testing(args)
    
    # 6. Generate reports
    print("\n\nStep 5/5: Generating final reports...")
    create_result_plots()
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print("\nResults saved to:")
    print("  - results/logs/")
    print("  - results/checkpoints/")
    print("  - results/plots/")


def main():
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("BREAST CANCER MRI LESION DETECTION")
    print("Swin3D Models: CFN-Encoder, CFN-Decoder, DAFU")
    print("=" * 70 + "\n")
    
    # execute based on mode
    if args.mode == 'verify':
        verify_installation()
    
    elif args.mode == 'augment':
        run_augmentation(args)
    
    elif args.mode == 'preprocess':
        run_preprocessing(args)
    
    elif args.mode == 'train':
        run_training(args)
    
    elif args.mode == 'test':
        run_testing(args)
    
    elif args.mode == 'all':
        run_all(args)
    
    else:
        print(f"Unknown mode: {args.mode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
