"""
Visualization utilities for training and evaluation
Generates plots, charts, and visual analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from typing import List, Dict, Optional
import json


# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def plot_training_curves(log_dir: str, save_path: Optional[str] = None):
    """
    Plot training curves from TensorBoard logs
    
    Args:
        log_dir: Directory containing TensorBoard logs
        save_path: Path to save the plot
    """
    from tensorboard.backend.event_processing import event_accumulator
    
    log_dir = Path(log_dir)
    
    # Find event files
    event_files = list(log_dir.rglob('events.out.tfevents.*'))
    
    if not event_files:
        print(f"No TensorBoard logs found in {log_dir}")
        return
    
    # Read events
    ea = event_accumulator.EventAccumulator(str(event_files[0]))
    ea.Reload()
    
    # Get available tags
    tags = ea.Tags()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot loss
    if 'train/loss' in tags['scalars'] and 'val/loss' in tags['scalars']:
        train_loss = ea.Scalars('train/loss')
        val_loss = ea.Scalars('val/loss')
        
        ax = axes[0, 0]
        ax.plot([x.step for x in train_loss], [x.value for x in train_loss], label='Train')
        ax.plot([x.step for x in val_loss], [x.value for x in val_loss], label='Val')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training and Validation Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot accuracy
    if 'train/accuracy' in tags['scalars'] and 'val/accuracy' in tags['scalars']:
        train_acc = ea.Scalars('train/accuracy')
        val_acc = ea.Scalars('val/accuracy')
        
        ax = axes[0, 1]
        ax.plot([x.step for x in train_acc], [x.value for x in train_acc], label='Train')
        ax.plot([x.step for x in val_acc], [x.value for x in val_acc], label='Val')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Training and Validation Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot F1-score
    if 'val/f1_score' in tags['scalars']:
        f1 = ea.Scalars('val/f1_score')
        
        ax = axes[1, 0]
        ax.plot([x.step for x in f1], [x.value for x in f1])
        ax.set_xlabel('Epoch')
        ax.set_ylabel('F1-Score')
        ax.set_title('Validation F1-Score')
        ax.grid(True, alpha=0.3)
    
    # Plot learning rate
    if 'train/lr' in tags['scalars']:
        lr = ea.Scalars('train/lr')
        
        ax = axes[1, 1]
        ax.plot([x.step for x in lr], [x.value for x in lr])
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_model_comparison(results_dir: str, save_path: Optional[str] = None):
    """
    Compare multiple models on classification metrics
    
    Args:
        results_dir: Directory containing evaluation results
        save_path: Path to save the plot
    """
    results_dir = Path(results_dir)
    
    # Collect results from all models
    models_data = []
    
    for model_dir in results_dir.iterdir():
        if model_dir.is_dir():
            results_file = model_dir / 'evaluation_results.json'
            if results_file.exists():
                with open(results_file, 'r') as f:
                    results = json.load(f)
                
                model_name = model_dir.name
                cls_metrics = results['classification']['metrics']
                
                models_data.append({
                    'Model': model_name,
                    'Accuracy': cls_metrics['accuracy'],
                    'Precision': cls_metrics['precision'],
                    'Recall': cls_metrics['recall'],
                    'F1-Score': cls_metrics['f1_score'],
                    'AUC-ROC': cls_metrics['auc_roc']
                })
    
    if not models_data:
        print("No evaluation results found")
        return
    
    df = pd.DataFrame(models_data)
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    x = np.arange(len(metrics))
    width = 0.25
    
    for i, (_, row) in enumerate(df.iterrows()):
        offset = (i - len(df) / 2) * width + width / 2
        values = [row[m] for m in metrics]
        ax.bar(x + offset, values, width, label=row['Model'])
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison - Classification Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_segmentation_comparison(results_dir: str, save_path: Optional[str] = None):
    """
    Compare segmentation metrics across models
    
    Args:
        results_dir: Directory containing evaluation results
        save_path: Path to save the plot
    """
    results_dir = Path(results_dir)
    
    models_data = []
    
    for model_dir in results_dir.iterdir():
        if model_dir.is_dir():
            results_file = model_dir / 'evaluation_results.json'
            if results_file.exists():
                with open(results_file, 'r') as f:
                    results = json.load(f)
                
                if results['segmentation']:
                    model_name = model_dir.name
                    seg = results['segmentation']
                    
                    models_data.append({
                        'Model': model_name,
                        'Dice': seg['dice']['mean'],
                        'Dice_Std': seg['dice']['std'],
                        'IoU': seg['iou']['mean'],
                        'IoU_Std': seg['iou']['std']
                    })
    
    if not models_data:
        print("No segmentation results found")
        return
    
    df = pd.DataFrame(models_data)
    
    # Create grouped bar plot with error bars
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(df))
    width = 0.35
    
    ax.bar(x - width/2, df['Dice'], width, yerr=df['Dice_Std'], 
           label='Dice', capsize=5, alpha=0.8)
    ax.bar(x + width/2, df['IoU'], width, yerr=df['IoU_Std'],
           label='IoU', capsize=5, alpha=0.8)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Segmentation Metrics Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(df['Model'], rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Segmentation comparison saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_predictions(
    images: np.ndarray,
    masks: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    num_samples: int = 8,
    save_path: Optional[str] = None
):
    """
    Visualize sample predictions
    
    Args:
        images: Input images (B, C, D, H, W)
        masks: Ground truth masks (B, D, H, W)
        predictions: Predicted masks (B, D, H, W)
        labels: Classification labels
        num_samples: Number of samples to visualize
        save_path: Path to save the plot
    """
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes[np.newaxis, :]
    
    for i in range(num_samples):
        # Take middle slice
        img = images[i, 0]
        mask = masks[i]
        pred = predictions[i]
        
        mid_slice = img.shape[0] // 2
        
        # Original image
        axes[i, 0].imshow(img[mid_slice], cmap='gray')
        axes[i, 0].set_title(f'Image (Label: {labels[i]})')
        axes[i, 0].axis('off')
        
        # Ground truth mask
        axes[i, 1].imshow(img[mid_slice], cmap='gray')
        axes[i, 1].imshow(mask[mid_slice], cmap='Reds', alpha=0.5)
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        # Predicted mask
        axes[i, 2].imshow(img[mid_slice], cmap='gray')
        axes[i, 2].imshow(pred[mid_slice], cmap='Blues', alpha=0.5)
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')
        
        # Overlay
        axes[i, 3].imshow(img[mid_slice], cmap='gray')
        axes[i, 3].imshow(mask[mid_slice], cmap='Reds', alpha=0.3)
        axes[i, 3].imshow(pred[mid_slice], cmap='Blues', alpha=0.3)
        axes[i, 3].set_title('Overlay (Red: GT, Blue: Pred)')
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_metrics_distribution(metrics_csv: str, save_path: Optional[str] = None):
    """
    Plot distribution of segmentation metrics
    
    Args:
        metrics_csv: Path to CSV file with metrics
        save_path: Path to save the plot
    """
    df = pd.read_csv(metrics_csv)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Dice distribution
    ax = axes[0, 0]
    ax.hist(df['dice'], bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(df['dice'].mean(), color='red', linestyle='--', label=f'Mean: {df["dice"].mean():.3f}')
    ax.set_xlabel('Dice Coefficient')
    ax.set_ylabel('Frequency')
    ax.set_title('Dice Coefficient Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # IoU distribution
    ax = axes[0, 1]
    ax.hist(df['iou'], bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(df['iou'].mean(), color='red', linestyle='--', label=f'Mean: {df["iou"].mean():.3f}')
    ax.set_xlabel('IoU Score')
    ax.set_ylabel('Frequency')
    ax.set_title('IoU Score Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Hausdorff distance
    ax = axes[1, 0]
    ax.hist(df['hausdorff_distance'], bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(df['hausdorff_distance'].mean(), color='red', linestyle='--',
               label=f'Mean: {df["hausdorff_distance"].mean():.2f}')
    ax.set_xlabel('Hausdorff Distance (mm)')
    ax.set_ylabel('Frequency')
    ax.set_title('Hausdorff Distance Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Box plot
    ax = axes[1, 1]
    metrics_to_plot = ['dice', 'iou', 'precision', 'recall']
    ax.boxplot([df[m] for m in metrics_to_plot], labels=metrics_to_plot)
    ax.set_ylabel('Score')
    ax.set_title('Segmentation Metrics Box Plot')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics distribution saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_result_plots(results_base_dir: str = 'results'):
    """
    Generate all visualization plots for results
    
    Args:
        results_base_dir: Base directory containing all results
    """
    results_base_dir = Path(results_base_dir)
    plots_dir = results_base_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("GENERATING RESULT VISUALIZATIONS")
    print("="*70)
    
    # Training curves for each model
    print("\nGenerating training curves...")
    for log_dir in (results_base_dir / 'logs').glob('*'):
        if log_dir.is_dir():
            model_name = log_dir.name.split('_')[0]  # Extract model name
            save_path = plots_dir / f'{model_name}_training_curves.png'
            try:
                plot_training_curves(str(log_dir), str(save_path))
            except Exception as e:
                print(f"Could not plot training curves for {model_name}: {e}")
    
    # Model comparison
    print("\nGenerating model comparison plots...")
    try:
        plot_model_comparison(
            str(results_base_dir),
            str(plots_dir / 'model_comparison_classification.png')
        )
    except Exception as e:
        print(f"Could not create model comparison: {e}")
    
    try:
        plot_segmentation_comparison(
            str(results_base_dir),
            str(plots_dir / 'model_comparison_segmentation.png')
        )
    except Exception as e:
        print(f"Could not create segmentation comparison: {e}")
    
    # Metrics distributions
    print("\nGenerating metrics distribution plots...")
    for model_dir in results_base_dir.iterdir():
        if model_dir.is_dir() and model_dir.name not in ['logs', 'checkpoints', 'plots']:
            for dataset_dir in model_dir.iterdir():
                if dataset_dir.is_dir():
                    metrics_csv = dataset_dir / 'segmentation_metrics.csv'
                    if metrics_csv.exists():
                        save_path = plots_dir / f'{model_dir.name}_{dataset_dir.name}_metrics_dist.png'
                        try:
                            plot_metrics_distribution(str(metrics_csv), str(save_path))
                        except Exception as e:
                            print(f"Could not plot metrics for {model_dir.name}/{dataset_dir.name}: {e}")
    
    print("\n" + "="*70)
    print(f"VISUALIZATIONS COMPLETE")
    print(f"Plots saved to: {plots_dir}")
    print("="*70 + "\n")


if __name__ == "__main__":
    # [TODO] Test visualization
    print("Visualization module loaded successfully")
    
    # example: generate all plots
    # create_result_plots('results')
