"""
Training script for all three models
supports multi-task learning (classification + segmentation)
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

from src.models.msf_swin3d_cfn import swin3d_cfn_tiny
from src.models.swin3d_cfn_decoder import swin3d_cfn_decoder_tiny
from src.models.swin3d_dafu import swin3d_dafu_base
from src.data.dataset import BreastMRIDataset, DukeBreastMRIDataset
from src.utils.losses import CombinedLoss
from src.utils.metrics import compute_metrics


def get_model(model_name: str, num_classes=2, num_seg_classes=2):
    """Get model by name"""
    if model_name == 'msf_swin3d_cfn':
        return swin3d_cfn_tiny(num_classes=num_classes)
    elif model_name == 'swin3d_cfn_decoder':
        return swin3d_cfn_decoder_tiny(
            num_classes=num_classes,
            num_seg_classes=num_seg_classes
        )
    elif model_name == 'swin3d_dafu':
        return swin3d_dafu_base(
            num_classes=num_classes,
            num_seg_classes=num_seg_classes
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def get_dataloaders(dataset_name: str, batch_size: int = 8, num_workers: int = 4):
    """Get train and val dataloaders"""
    
    if dataset_name == 'duke':
        data_dir = 'dataset/duke'
        DatasetClass = DukeBreastMRIDataset
    elif dataset_name == 'augmented':
        data_dir = 'dataset/augmented'
        DatasetClass = BreastMRIDataset
    elif dataset_name == 'raw':
        data_dir = 'dataset/raw'
        DatasetClass = BreastMRIDataset
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    train_dataset = DatasetClass(
        data_dir=data_dir,
        mode='train',
        use_segmentation=True
    )
    
    val_dataset = DatasetClass(
        data_dir=data_dir,
        mode='val',
        use_segmentation=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    epoch,
    writer,
    has_segmentation=True
):
    """Train for one epoch"""
    model.train()
    
    total_loss = 0
    cls_correct = 0
    cls_total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        if has_segmentation:
            masks = batch['mask'].to(device)
            cls_logits, seg_logits = model(images)
            loss = criterion(cls_logits, labels, seg_logits, masks)
        else:
            cls_logits = model(images)
            loss = criterion(cls_logits, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        _, predicted = cls_logits.max(1)
        cls_total += labels.size(0)
        cls_correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': total_loss / (batch_idx + 1),
            'acc': 100. * cls_correct / cls_total
        })
        
        # Log to tensorboard
        global_step = epoch * len(train_loader) + batch_idx
        writer.add_scalar('train/loss', loss.item(), global_step)
        writer.add_scalar('train/accuracy', 100. * cls_correct / cls_total, global_step)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * cls_correct / cls_total
    
    return avg_loss, accuracy


def validate(
    model,
    val_loader,
    criterion,
    device,
    epoch,
    writer,
    has_segmentation=True
):
    """Validate model"""
    model.eval()
    
    total_loss = 0
    cls_correct = 0
    cls_total = 0
    
    all_predictions = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Validation')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            if has_segmentation:
                masks = batch['mask'].to(device)
                cls_logits, seg_logits = model(images)
                loss = criterion(cls_logits, labels, seg_logits, masks)
            else:
                cls_logits = model(images)
                loss = criterion(cls_logits, labels)
            
            total_loss += loss.item()
            
            # Classification metrics
            probs = torch.softmax(cls_logits, dim=1)
            _, predicted = cls_logits.max(1)
            cls_total += labels.size(0)
            cls_correct += predicted.eq(labels).sum().item()
            
            # Store for metrics
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            
            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'acc': 100. * cls_correct / cls_total
            })
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100. * cls_correct / cls_total
    
    # Compute detailed metrics
    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probs)
    )
    
    # Log to tensorboard
    writer.add_scalar('val/loss', avg_loss, epoch)
    writer.add_scalar('val/accuracy', accuracy, epoch)
    writer.add_scalar('val/f1_score', metrics['f1_score'], epoch)
    writer.add_scalar('val/auc_roc', metrics['auc_roc'], epoch)
    writer.add_scalar('val/auc_pr', metrics['auc_pr'], epoch)
    
    return avg_loss, accuracy, metrics


def train_model(
    model_name: str,
    config: dict,
    dataset: str = 'duke',
    device=None
):
    """
    Main training function
    
    Args:
        model_name: Name of model to train
        config: Training configuration
        dataset: Dataset to use ('duke', 'augmented', 'raw')
        device: Device to use
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nTraining {model_name} on {dataset} dataset")
    print(f"Device: {device}")
    
    # Create model
    has_segmentation = model_name in ['swin3d_cfn_decoder', 'swin3d_dafu']
    model = get_model(model_name)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params / 1e6:.1f}M")
    print(f"Trainable parameters: {trainable_params / 1e6:.1f}M")
    
    # Get dataloaders
    train_loader, val_loader = get_dataloaders(
        dataset_name=dataset,
        batch_size=config.get('batch_size', 8),
        num_workers=config.get('num_workers', 4)
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Loss function
    criterion = CombinedLoss(has_segmentation=has_segmentation)
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.get('lr', 1e-4),
        weight_decay=config.get('weight_decay', 1e-5)
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config.get('epochs', 100) // 4,
        T_mult=1,
        eta_min=1e-6
    )
    
    # Tensorboard writer
    log_dir = Path('results/logs') / f"{model_name}_{dataset}_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir)
    
    # Training loop
    best_val_loss = float('inf')
    best_val_acc = 0
    patience = config.get('patience', 15)
    patience_counter = 0
    
    checkpoint_dir = Path('results/checkpoints') / model_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nStarting training for {config.get('epochs', 100)} epochs...")
    print(f"Logs: {log_dir}")
    print(f"Checkpoints: {checkpoint_dir}")
    
    for epoch in range(1, config.get('epochs', 100) + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{config.get('epochs', 100)}")
        print(f"{'='*60}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, writer, has_segmentation
        )
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate
        val_loss, val_acc, val_metrics = validate(
            model, val_loader, criterion,
            device, epoch, writer, has_segmentation
        )
        
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Val F1: {val_metrics['f1_score']:.4f}, " +
              f"Val AUC-ROC: {val_metrics['auc_roc']:.4f}")
        
        # learning rate step
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('train/lr', current_lr, epoch)
        print(f"Learning rate: {current_lr:.6f}")
        
        # save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            
            checkpoint_path = checkpoint_dir / f"{model_name}_best.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_metrics': val_metrics,
                'config': config
            }, checkpoint_path)
            
            print(f"✓ Saved best model (loss: {val_loss:.4f}, acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{patience})")
        
        # early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
        
        # save checkpoint every 10 epochs
        if epoch % 10 == 0:
            checkpoint_path = checkpoint_dir / f"{model_name}_epoch_{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, checkpoint_path)
    
    writer.close()
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Best Val Acc: {best_val_acc:.2f}%")
    print(f"{'='*60}\n")
    
    # save final model to models directory
    final_model_path = Path('models') / f"{model_name}.pth"
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to: {final_model_path}")


if __name__ == "__main__":
    # [EX] example usage
    config = {
        'batch_size': 8,
        'epochs': 100,
        'lr': 1e-4,
        'weight_decay': 1e-5,
        'patience': 15,
        'num_workers': 4
    }
    
    train_model(
        model_name='swin3d_dafu',
        config=config,
        dataset='duke'
    )
