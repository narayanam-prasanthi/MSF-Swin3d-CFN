"""
Evaluator class for model evaluation
Handles comprehensive testing and metric computation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Optional
import json
import pandas as pd
from sklearn.model_selection import KFold


class Evaluator:
    """
    - evaluator class for comprehensive model evaluation
    - supports classification and segmentation tasks
    """
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: torch.device = None,
        output_dir: str = 'results/evaluation',
        has_segmentation: bool = True
    ):
        self.model = model
        self.test_loader = test_loader
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.has_segmentation = has_segmentation
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"Evaluator initialized on device: {self.device}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
    
    def evaluate_classification(self) -> Dict:
        """Evaluate classification performance"""
        print("\\n" + "="*70)
        print("Evaluating Classification Performance")
        print("="*70)
        
        all_predictions = []
        all_labels = []
        all_probs = []
        all_patient_ids = []
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Testing')
            
            for batch in pbar:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                if self.has_segmentation:
                    cls_logits, _ = self.model(images)
                else:
                    cls_logits = self.model(images)
                
                probs = F.softmax(cls_logits, dim=1)
                _, predicted = cls_logits.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
                
                if 'patient_id' in batch:
                    all_patient_ids.extend(batch['patient_id'])
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Import metrics functions here
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score, confusion_matrix
        )
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(all_labels, all_predictions),
            'precision': precision_score(all_labels, all_predictions, average='binary', zero_division=0),
            'recall': recall_score(all_labels, all_predictions, average='binary', zero_division=0),
            'f1_score': f1_score(all_labels, all_predictions, average='binary', zero_division=0),
            'auc_roc': roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0,
            'auc_pr': average_precision_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
        }
        
        cm = confusion_matrix(all_labels, all_predictions)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = 0
        
        cm_dict = {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
        
        print("\\nClassification Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
        print(f"  AUC-PR:    {metrics['auc_pr']:.4f}")
        
        print(f"\\nConfusion Matrix:")
        print(f"  TN: {cm_dict['tn']:4d}  FP: {cm_dict['fp']:4d}")
        print(f"  FN: {cm_dict['fn']:4d}  TP: {cm_dict['tp']:4d}")
        
        results = {
            'metrics': metrics,
            'confusion_matrix': cm_dict
        }
        
        # Save predictions
        predictions_df = pd.DataFrame({
            'true_label': all_labels,
            'predicted_label': all_predictions,
            'probability': all_probs,
            'patient_id': all_patient_ids if all_patient_ids else range(len(all_labels))
        })
        predictions_df.to_csv(self.output_dir / 'predictions.csv', index=False)
        
        return results
    
    def evaluate_segmentation(self) -> Dict:
        """Evaluate segmentation performance"""
        if not self.has_segmentation:
            print("Model does not perform segmentation")
            return {}
        
        print("\\n" + "="*70)
        print("Evaluating Segmentation Performance")
        print("="*70)
        
        all_dice = []
        all_iou = []
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Testing Segmentation')
            
            for batch in pbar:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                _, seg_logits = self.model(images)
                
                seg_pred = torch.sigmoid(seg_logits)
                if seg_pred.shape[1] > 1:
                    seg_pred = seg_pred[:, 1:, :, :, :]
                seg_pred = (seg_pred > 0.5).float().squeeze(1)
                
                for pred, gt in zip(seg_pred, masks):
                    pred_np = pred.cpu().numpy()
                    gt_np = gt.cpu().numpy()
                    
                    # Dice
                    intersection = (pred_np * gt_np).sum()
                    dice = (2. * intersection + 1e-6) / (pred_np.sum() + gt_np.sum() + 1e-6)
                    
                    # IoU
                    union = pred_np.sum() + gt_np.sum() - intersection
                    iou = (intersection + 1e-6) / (union + 1e-6)
                    
                    all_dice.append(dice)
                    all_iou.append(iou)
        
        all_dice = np.array(all_dice)
        all_iou = np.array(all_iou)
        
        results = {
            'dice': {
                'mean': float(np.mean(all_dice)),
                'std': float(np.std(all_dice)),
                'min': float(np.min(all_dice)),
                'max': float(np.max(all_dice))
            },
            'iou': {
                'mean': float(np.mean(all_iou)),
                'std': float(np.std(all_iou)),
                'min': float(np.min(all_iou)),
                'max': float(np.max(all_iou))
            }
        }
        
        print("\\nSegmentation Metrics:")
        print(f"  Dice: {results['dice']['mean']:.4f} ± {results['dice']['std']:.4f}")
        print(f"  IoU:  {results['iou']['mean']:.4f} ± {results['iou']['std']:.4f}")
        
        return results
    
    def evaluate(self) -> Dict:
        """Run complete evaluation"""
        print("\\n" + "="*70)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*70)
        
        cls_results = self.evaluate_classification()
        seg_results = {}
        if self.has_segmentation:
            seg_results = self.evaluate_segmentation()
        
        results = {
            'classification': cls_results,
            'segmentation': seg_results,
            'test_samples': len(self.test_loader.dataset)
        }
        
        results_path = self.output_dir / 'evaluation_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\\n{'='*70}")
        print("Evaluation Complete!")
        print(f"Results saved to: {self.output_dir}")
        print(f"{'='*70}\\n")
        
        return results
