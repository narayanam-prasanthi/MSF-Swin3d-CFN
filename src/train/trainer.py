"""
Trainer class for model training
handles training loop, validation, checkpointing, and logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import time
from tqdm import tqdm
import numpy as np
from typing import Dict, Optional
import json

from src.utils.metrics import compute_metrics, compute_segmentation_metrics
from src.utils.losses import CombinedLoss


class Trainer:
    """
    - trainer class for training deep learning models
    - supports multi-task learning (classification + segmentation)
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        device: torch.device = None,
        config: Dict = None,
        checkpoint_dir: str = 'results/checkpoints',
        log_dir: str = 'results/logs',
        has_segmentation: bool = True
    ):
        """
        Args:
            model: Neural network model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler (optional)
            device: Device to use (cuda/cpu)
            config: Training configuration
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for TensorBoard logs
            has_segmentation: Whether model performs segmentation
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config if config else {}
        self.has_segmentation = has_segmentation
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Setup directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(self.log_dir)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        
        # Mixed precision training
        self.use_amp = config.get('mixed_precision', False)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Gradient clipping
        self.gradient_clip = config.get('gradient_clip', 1.0)
        
        # Logging frequency
        self.log_freq = config.get('log_freq', 10)
        
        print(f"Trainer initialized on device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"Gradient clipping: {self.gradient_clip}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        cls_correct = 0
        cls_total = 0
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    if self.has_segmentation:
                        masks = batch['mask'].to(self.device)
                        cls_logits, seg_logits = self.model(images)
                        loss = self.criterion(cls_logits, labels, seg_logits, masks)
                    else:
                        cls_logits = self.model(images)
                        loss = self.criterion(cls_logits, labels)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                if self.has_segmentation:
                    masks = batch['mask'].to(self.device)
                    cls_logits, seg_logits = self.model(images)
                    loss = self.criterion(cls_logits, labels, seg_logits, masks)
                else:
                    cls_logits = self.model(images)
                    loss = self.criterion(cls_logits, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                # Optimizer step
                self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            _, predicted = cls_logits.max(1)
            cls_total += labels.size(0)
            cls_correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            accuracy = 100. * cls_correct / cls_total
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{accuracy:.2f}%'
            })
            
            # Log to tensorboard
            if batch_idx % self.log_freq == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/loss_step', loss.item(), global_step)
                self.writer.add_scalar('train/accuracy_step', accuracy, global_step)
        
        # Epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * cls_correct / cls_total
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()
        
        total_loss = 0.0
        cls_correct = 0
        cls_total = 0
        
        all_predictions = []
        all_labels = []
        all_probs = []
        
        # Segmentation metrics
        all_dice = []
        all_iou = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
            
            for batch_idx, batch in enumerate(pbar):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                if self.has_segmentation:
                    masks = batch['mask'].to(self.device)
                    cls_logits, seg_logits = self.model(images)
                    loss = self.criterion(cls_logits, labels, seg_logits, masks)
                    
                    # Segmentation metrics
                    seg_pred = torch.sigmoid(seg_logits)
                    seg_pred = (seg_pred > 0.5).float()
                    
                    for pred, gt in zip(seg_pred, masks):
                        pred_np = pred.cpu().numpy()
                        gt_np = gt.cpu().numpy()
                        seg_metrics = compute_segmentation_metrics(pred_np, gt_np)
                        all_dice.append(seg_metrics['dice'])
                        all_iou.append(seg_metrics['iou'])
                else:
                    cls_logits = self.model(images)
                    loss = self.criterion(cls_logits, labels)
                
                total_loss += loss.item()
                
                # Classification metrics
                probs = torch.softmax(cls_logits, dim=1)
                _, predicted = cls_logits.max(1)
                cls_total += labels.size(0)
                cls_correct += predicted.eq(labels).sum().item()
                
                # Store for detailed metrics
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
                
                # Update progress bar
                avg_loss = total_loss / (batch_idx + 1)
                accuracy = 100. * cls_correct / cls_total
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{accuracy:.2f}%'
                })
        
        # Compute detailed metrics
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * cls_correct / cls_total
        
        detailed_metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_predictions),
            np.array(all_probs)
        )
        
        results = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': detailed_metrics['precision'],
            'recall': detailed_metrics['recall'],
            'f1_score': detailed_metrics['f1_score'],
            'auc_roc': detailed_metrics['auc_roc'],
            'auc_pr': detailed_metrics['auc_pr']
        }
        
        # Add segmentation metrics if applicable
        if self.has_segmentation and len(all_dice) > 0:
            results['dice'] = np.mean(all_dice)
            results['iou'] = np.mean(all_iou)
        
        return results
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model: {best_path}")
        
        # Keep only last N checkpoints
        max_checkpoints = self.config.get('max_checkpoints', 5)
        checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pth'))
        if len(checkpoints) > max_checkpoints:
            for old_checkpoint in checkpoints[:-max_checkpoints]:
                old_checkpoint.unlink()
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self, num_epochs: int, patience: int = 15):
        """
        Main training loop
        
        Args:
            num_epochs: Number of epochs to train
            patience: Early stopping patience
        """
        print(f"\n{'='*70}")
        print(f"Starting Training")
        print(f"{'='*70}")
        print(f"Epochs: {num_epochs}")
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"{'='*70}\n")
        
        start_epoch = self.current_epoch + 1
        
        for epoch in range(start_epoch, num_epochs + 1):
            self.current_epoch = epoch
            
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*70}")
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, " +
                  f"Accuracy: {train_metrics['accuracy']:.2f}%")
            
            # Validate
            val_metrics = self.validate(epoch)
            
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, " +
                  f"Accuracy: {val_metrics['accuracy']:.2f}%")
            print(f"        Precision: {val_metrics['precision']:.4f}, " +
                  f"Recall: {val_metrics['recall']:.4f}, " +
                  f"F1: {val_metrics['f1_score']:.4f}")
            print(f"        AUC-ROC: {val_metrics['auc_roc']:.4f}, " +
                  f"AUC-PR: {val_metrics['auc_pr']:.4f}")
            
            if self.has_segmentation and 'dice' in val_metrics:
                print(f"        Dice: {val_metrics['dice']:.4f}, " +
                      f"IoU: {val_metrics['iou']:.4f}")
            
            # Log to tensorboard
            self.writer.add_scalar('train/loss', train_metrics['loss'], epoch)
            self.writer.add_scalar('train/accuracy', train_metrics['accuracy'], epoch)
            self.writer.add_scalar('val/loss', val_metrics['loss'], epoch)
            self.writer.add_scalar('val/accuracy', val_metrics['accuracy'], epoch)
            self.writer.add_scalar('val/f1_score', val_metrics['f1_score'], epoch)
            self.writer.add_scalar('val/auc_roc', val_metrics['auc_roc'], epoch)
            
            if self.has_segmentation and 'dice' in val_metrics:
                self.writer.add_scalar('val/dice', val_metrics['dice'], epoch)
            
            # Learning rate step
            if self.scheduler:
                self.scheduler.step()
                current_lr = self.optimizer.param_groups[0]['lr']
                self.writer.add_scalar('train/lr', current_lr, epoch)
                print(f"        Learning rate: {current_lr:.6f}")
            
            # Check for improvement
            is_best = False
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_f1 = val_metrics['f1_score']
                self.patience_counter = 0
                is_best = True
                print(f"✓ New best model!")
            else:
                self.patience_counter += 1
                print(f"No improvement ({self.patience_counter}/{patience})")
            
            # Save checkpoint
            if epoch % self.config.get('save_freq', 10) == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Early stopping
            if self.patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break
        
        # Training complete
        print(f"\n{'='*70}")
        print("Training Complete!")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        print(f"Best Val Accuracy: {self.best_val_acc:.2f}%")
        print(f"Best Val F1-Score: {self.best_val_f1:.4f}")
        print(f"{'='*70}\n")
        
        self.writer.close()
        
        # Save training summary
        summary = {
            'total_epochs': self.current_epoch,
            'best_val_loss': float(self.best_val_loss),
            'best_val_accuracy': float(self.best_val_acc),
            'best_val_f1': float(self.best_val_f1),
            'config': self.config
        }
        
        summary_path = self.checkpoint_dir / 'training_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Training summary saved to: {summary_path}")


if __name__ == "__main__":
    # [EX] example usage for running directly (only dev)
    print("Trainer module loaded successfully")
