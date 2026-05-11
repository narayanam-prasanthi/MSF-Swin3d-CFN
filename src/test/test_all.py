"""
Testing and evaluation script for all models
computes comprehensive metrics and generates reports
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json
import pandas as pd

from src.models.msf_swin3d_cfn import swin3d_cfn_tiny
from src.models.swin3d_cfn_decoder import swin3d_cfn_decoder_tiny
from src.models.swin3d_dafu import swin3d_dafu_base
from src.data.dataset import BreastMRIDataset, DukeBreastMRIDataset
from src.utils.metrics import (
    compute_metrics, compute_segmentation_metrics,
    compute_confusion_matrix, plot_roc_curve, plot_confusion_matrix
)


def get_model(model_name: str):
    """Get model by name"""
    if model_name == 'msf_swin3d_cfn':
        return swin3d_cfn_tiny()
    elif model_name == 'swin3d_cfn_decoder':
        return swin3d_cfn_decoder_tiny()
    elif model_name == 'swin3d_dafu':
        return swin3d_dafu_base()
    else:
        raise ValueError(f"Unknown model: {model_name}")


def load_checkpoint(model, checkpoint_path):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    return model


def test_classification(model, test_loader, device, has_segmentation=True):
    """Test classification performance"""
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        
        for batch in pbar:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            if has_segmentation:
                cls_logits, _ = model(images)
            else:
                cls_logits = model(images)
            
            # Get predictions
            probs = F.softmax(cls_logits, dim=1)
            _, predicted = cls_logits.max(1)
            
            # Store results
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    # Compute metrics
    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probs)
    )
    
    return metrics, all_predictions, all_labels, all_probs


def test_segmentation(model, test_loader, device):
    """Test segmentation performance"""
    model.eval()
    
    all_dice = []
    all_iou = []
    all_precision = []
    all_recall = []
    all_hausdorff = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing Segmentation')
        
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            # Forward pass
            _, seg_logits = model(images)
            
            # Get predictions
            seg_pred = torch.sigmoid(seg_logits)
            seg_pred = (seg_pred > 0.5).float()
            
            # Compute metrics for each sample
            for pred, gt in zip(seg_pred, masks):
                pred_np = pred.cpu().numpy()
                gt_np = gt.cpu().numpy()
                
                seg_metrics = compute_segmentation_metrics(pred_np, gt_np)
                
                all_dice.append(seg_metrics['dice'])
                all_iou.append(seg_metrics['iou'])
                all_precision.append(seg_metrics['precision'])
                all_recall.append(seg_metrics['recall'])
                all_hausdorff.append(seg_metrics['hausdorff_distance'])
    
    # Aggregate metrics
    seg_results = {
        'dice_mean': np.mean(all_dice),
        'dice_std': np.std(all_dice),
        'dice_min': np.min(all_dice),
        'dice_max': np.max(all_dice),
        'iou_mean': np.mean(all_iou),
        'iou_std': np.std(all_iou),
        'precision_mean': np.mean(all_precision),
        'precision_std': np.std(all_precision),
        'recall_mean': np.mean(all_recall),
        'recall_std': np.std(all_recall),
        'hausdorff_mean': np.mean(all_hausdorff),
        'hausdorff_std': np.std(all_hausdorff)
    }
    
    return seg_results


def test_model(
    model_name: str,
    dataset: str = 'duke',
    checkpoint: str = None,
    device=None
):
    """
    Main testing function
    
    Args:
        model_name: Name of model to test
        dataset: Dataset to test on
        checkpoint: Path to model checkpoint (if None, loads from models/)
        device: Device to use
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*70}")
    print(f"Testing {model_name} on {dataset} dataset")
    print(f"Device: {device}")
    print(f"{'='*70}\n")
    
    # Create model
    has_segmentation = model_name in ['swin3d_cfn_decoder', 'swin3d_dafu']
    model = get_model(model_name)
    
    # Load checkpoint
    if checkpoint is None:
        checkpoint = Path('models') / f"{model_name}.pth"
    
    if Path(checkpoint).exists():
        print(f"Loading checkpoint: {checkpoint}")
        model = load_checkpoint(model, checkpoint)
    else:
        print(f"Warning: Checkpoint not found: {checkpoint}")
        print("Using randomly initialized model")
    
    model = model.to(device)
    model.eval()
    
    # Get test dataloader
    if dataset == 'duke':
        data_dir = 'dataset/duke'
        DatasetClass = DukeBreastMRIDataset
    elif dataset == 'augmented':
        data_dir = 'dataset/augmented'
        DatasetClass = BreastMRIDataset
    else:
        data_dir = 'dataset/raw'
        DatasetClass = BreastMRIDataset
    
    test_dataset = DatasetClass(
        data_dir=data_dir,
        mode='test',
        use_segmentation=has_segmentation
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=4
    )
    
    print(f"Test samples: {len(test_dataset)}\n")
    
    # Test classification
    print("Testing classification...")
    cls_metrics, predictions, labels, probs = test_classification(
        model, test_loader, device, has_segmentation
    )
    
    print("\nClassification Results:")
    print(f"  Accuracy:  {cls_metrics['accuracy']:.4f}")
    print(f"  Precision: {cls_metrics['precision']:.4f}")
    print(f"  Recall:    {cls_metrics['recall']:.4f}")
    print(f"  F1-Score:  {cls_metrics['f1_score']:.4f}")
    print(f"  AUC-ROC:   {cls_metrics['auc_roc']:.4f}")
    print(f"  AUC-PR:    {cls_metrics['auc_pr']:.4f}")
    
    # Confusion matrix
    cm = compute_confusion_matrix(labels, predictions)
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm['tn']}, FP: {cm['fp']}")
    print(f"  FN: {cm['fn']}, TP: {cm['tp']}")
    
    # Test segmentation if applicable
    if has_segmentation:
        print("\n" + "="*70)
        print("Testing segmentation...")
        seg_metrics = test_segmentation(model, test_loader, device)
        
        print("\nSegmentation Results:")
        print(f"  Dice:      {seg_metrics['dice_mean']:.4f} ± {seg_metrics['dice_std']:.4f}")
        print(f"  IoU:       {seg_metrics['iou_mean']:.4f} ± {seg_metrics['iou_std']:.4f}")
        print(f"  Precision: {seg_metrics['precision_mean']:.4f} ± {seg_metrics['precision_std']:.4f}")
        print(f"  Recall:    {seg_metrics['recall_mean']:.4f} ± {seg_metrics['recall_std']:.4f}")
        print(f"  Hausdorff: {seg_metrics['hausdorff_mean']:.2f} ± {seg_metrics['hausdorff_std']:.2f} mm")
    else:
        seg_metrics = None
    
    # Save results
    results_dir = Path('results') / model_name / dataset
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics to JSON
    results = {
        'model': model_name,
        'dataset': dataset,
        'classification': cls_metrics,
        'segmentation': seg_metrics,
        'confusion_matrix': cm
    }
    
    with open(results_dir / 'metrics.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'label': labels,
        'prediction': predictions,
        'probability': probs
    })
    predictions_df.to_csv(results_dir / 'predictions.csv', index=False)
    
    # Plot ROC curve
    plot_roc_curve(
        labels, probs,
        save_path=results_dir / 'roc_curve.png',
        title=f'{model_name} - {dataset}'
    )
    
    # Plot confusion matrix
    plot_confusion_matrix(
        cm,
        save_path=results_dir / 'confusion_matrix.png',
        title=f'{model_name} - {dataset}'
    )
    
    print(f"\n{'='*70}")
    print("Testing Complete!")
    print(f"Results saved to: {results_dir}")
    print(f"{'='*70}\n")
    
    return results


def compare_models(dataset='duke'):
    """Compare all three models on the same dataset"""
    print("\n" + "="*70)
    print(f"COMPARING ALL MODELS ON {dataset.upper()} DATASET")
    print("="*70 + "\n")
    
    models = ['msf_swin3d_cfn', 'swin3d_cfn_decoder', 'swin3d_dafu']
    
    all_results = []
    
    for model_name in models:
        results = test_model(model_name, dataset)
        all_results.append(results)
    
    # Create comparison table
    comparison_data = []
    for results in all_results:
        row = {
            'Model': results['model'],
            'Accuracy': results['classification']['accuracy'],
            'Precision': results['classification']['precision'],
            'Recall': results['classification']['recall'],
            'F1-Score': results['classification']['f1_score'],
            'AUC-ROC': results['classification']['auc_roc'],
            'AUC-PR': results['classification']['auc_pr']
        }
        
        if results['segmentation']:
            row['Dice'] = results['segmentation']['dice_mean']
            row['IoU'] = results['segmentation']['iou_mean']
        
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    print(comparison_df.to_string(index=False))
    
    # save comparison
    comparison_dir = Path('results/comparison')
    comparison_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comparison_dir / f'{dataset}_comparison.csv', index=False)
    
    print(f"\nComparison saved to: {comparison_dir / f'{dataset}_comparison.csv'}")


if __name__ == "__main__":
    # [TODO] test single model
    test_model('swin3d_dafu', 'duke')
    
    # for comparing all models
    # compare_models('duke')
