"""
Metrics computation for classification and segmentation
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from scipy.spatial.distance import directed_hausdorff
import matplotlib.pyplot as plt
import seaborn as sns


def compute_metrics(y_true, y_pred, y_prob):
    """
    Compute classification metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='binary', zero_division=0),
        'auc_roc': roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
        'auc_pr': average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
    }
    
    return metrics


def compute_confusion_matrix(y_true, y_pred):
    """Compute confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0
    
    return {
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'matrix': cm.tolist()
    }


def compute_dice_coefficient(pred, target, smooth=1e-6):
    """
    Compute Dice coefficient
    
    Args:
        pred: Predicted mask (binary)
        target: Ground truth mask (binary)
        smooth: Smoothing factor
    """
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice


def compute_iou(pred, target, smooth=1e-6):
    """
    Compute Intersection over Union (IoU)
    
    Args:
        pred: Predicted mask (binary)
        target: Ground truth mask (binary)
        smooth: Smoothing factor
    """
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    
    return iou


def compute_hausdorff_distance(pred, target):
    """
    Compute Hausdorff distance
    
    Args:
        pred: Predicted mask (binary)
        target: Ground truth mask (binary)
    """
    # Get coordinates of positive pixels
    pred_coords = np.argwhere(pred > 0.5)
    target_coords = np.argwhere(target > 0.5)
    
    if len(pred_coords) == 0 or len(target_coords) == 0:
        return float('inf')
    
    # Compute directed Hausdorff distances
    dist1 = directed_hausdorff(pred_coords, target_coords)[0]
    dist2 = directed_hausdorff(target_coords, pred_coords)[0]
    
    # Return maximum
    return max(dist1, dist2)


def compute_segmentation_metrics(pred, target):
    """
    Compute all segmentation metrics
    
    Args:
        pred: Predicted mask (binary)
        target: Ground truth mask (binary)
    """
    dice = compute_dice_coefficient(pred, target)
    iou = compute_iou(pred, target)
    
    # Precision and recall
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    tp = (pred_flat * target_flat).sum()
    fp = ((pred_flat == 1) & (target_flat == 0)).sum()
    fn = ((pred_flat == 0) & (target_flat == 1)).sum()
    
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    
    # Hausdorff distance
    try:
        hausdorff = compute_hausdorff_distance(pred, target)
    except:
        hausdorff = 0.0
    
    return {
        'dice': float(dice),
        'iou': float(iou),
        'precision': float(precision),
        'recall': float(recall),
        'hausdorff_distance': float(hausdorff)
    }


def plot_roc_curve(y_true, y_prob, save_path=None, title='ROC Curve'):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_precision_recall_curve(y_true, y_prob, save_path=None, title='Precision-Recall Curve'):
    """Plot Precision-Recall curve"""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auc_pr = average_precision_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2, label=f'AUC-PR = {auc_pr:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm_dict, save_path=None, title='Confusion Matrix'):
    """Plot confusion matrix"""
    cm = np.array([[cm_dict['tn'], cm_dict['fp']], 
                   [cm_dict['fn'], cm_dict['tp']]])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def compute_confidence_interval(data, confidence=0.95):
    """Compute confidence interval"""
    from scipy import stats
    
    mean = np.mean(data)
    sem = stats.sem(data)
    ci = sem * stats.t.ppf((1 + confidence) / 2., len(data) - 1)
    
    return mean, (mean - ci, mean + ci)


if __name__ == "__main__":
    # Test metrics
    y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.4, 0.6, 0.85, 0.15])
    
    metrics = compute_metrics(y_true, y_pred, y_prob)
    print("Classification Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    cm = compute_confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(f"  TN: {cm['tn']}, FP: {cm['fp']}")
    print(f"  FN: {cm['fn']}, TP: {cm['tp']}")
