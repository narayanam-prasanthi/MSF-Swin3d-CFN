"""
Loss functions for classification and segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss for segmentation"""
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, D, H, W) - predicted logits
            target: (B, D, H, W) - ground truth masks
        """
        pred = torch.sigmoid(pred)
        
        # Handle multi-class
        if pred.shape[1] > 1:
            pred = pred[:, 1:, :, :, :]  # Take foreground channel
        
        pred = pred.squeeze(1)
        
        pred_flat = pred.reshape(pred.shape[0], -1)
        target_flat = target.reshape(target.shape[0], -1)
        
        intersection = (pred_flat * target_flat).sum(1)
        union = pred_flat.sum(1) + target_flat.sum(1)
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    """Focal Loss for imbalanced classification"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Args:
            pred: (B, num_classes) - predicted logits
            target: (B,) - ground truth labels
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class TverskyLoss(nn.Module):
    """Tversky Loss for segmentation with controllable FP/FN trade-off"""
    def __init__(self, alpha=0.5, beta=0.5, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, D, H, W) - predicted logits
            target: (B, D, H, W) - ground truth masks
        """
        pred = torch.sigmoid(pred)
        
        if pred.shape[1] > 1:
            pred = pred[:, 1:, :, :, :]
        
        pred = pred.squeeze(1)
        
        pred_flat = pred.reshape(pred.shape[0], -1)
        target_flat = target.reshape(target.shape[0], -1)
        
        tp = (pred_flat * target_flat).sum(1)
        fp = ((1 - target_flat) * pred_flat).sum(1)
        fn = (target_flat * (1 - pred_flat)).sum(1)
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        return 1 - tversky.mean()


class CombinedLoss(nn.Module):
    """Combined loss for multi-task learning (classification + segmentation)"""
    def __init__(
        self,
        has_segmentation=True,
        cls_weight=1.0,
        seg_weight=1.0,
        use_focal=True,
        use_dice=True
    ):
        super().__init__()
        self.has_segmentation = has_segmentation
        self.cls_weight = cls_weight
        self.seg_weight = seg_weight
        
        # Classification loss
        if use_focal:
            self.cls_loss = FocalLoss()
        else:
            self.cls_loss = nn.CrossEntropyLoss()
        
        # Segmentation losses
        if has_segmentation:
            self.dice_loss = DiceLoss()
            self.bce_loss = nn.BCEWithLogitsLoss()
            self.use_dice = use_dice
    
    def forward(self, cls_logits, cls_targets, seg_logits=None, seg_targets=None):
        """
        Args:
            cls_logits: (B, num_classes) - classification logits
            cls_targets: (B,) - classification targets
            seg_logits: (B, C, D, H, W) - segmentation logits (optional)
            seg_targets: (B, D, H, W) - segmentation targets (optional)
        """
        # Classification loss
        loss_cls = self.cls_loss(cls_logits, cls_targets)
        total_loss = self.cls_weight * loss_cls
        
        # Segmentation loss
        if self.has_segmentation and seg_logits is not None and seg_targets is not None:
            # Dice loss
            if self.use_dice:
                loss_dice = self.dice_loss(seg_logits, seg_targets)
            else:
                loss_dice = torch.tensor(0.0, device=cls_logits.device)
            
            # BCE loss
            if seg_logits.shape[1] > 1:
                seg_logits = seg_logits[:, 1:, :, :, :]
            seg_logits = seg_logits.squeeze(1)
            
            loss_bce = self.bce_loss(seg_logits, seg_targets)
            
            # Combined segmentation loss
            loss_seg = 0.5 * loss_dice + 0.5 * loss_bce
            total_loss += self.seg_weight * loss_seg
        
        return total_loss


class WeightedCrossEntropyLoss(nn.Module):
    """Weighted Cross Entropy for class imbalance"""
    def __init__(self, class_weights=None):
        super().__init__()
        self.class_weights = class_weights
    
    def forward(self, pred, target):
        if self.class_weights is not None:
            return F.cross_entropy(pred, target, weight=self.class_weights)
        else:
            return F.cross_entropy(pred, target)


if __name__ == "__main__":
    # Test losses
    batch_size = 2
    num_classes = 2
    
    # Classification
    cls_logits = torch.randn(batch_size, num_classes)
    cls_targets = torch.randint(0, num_classes, (batch_size,))
    
    # Segmentation
    seg_logits = torch.randn(batch_size, 2, 64, 128, 128)
    seg_targets = torch.randint(0, 2, (batch_size, 64, 128, 128)).float()
    
    # Test combined loss
    criterion = CombinedLoss(has_segmentation=True)
    loss = criterion(cls_logits, cls_targets, seg_logits, seg_targets)
    
    print(f"Combined Loss: {loss.item():.4f}")
    
    # Test individual losses
    dice_loss = DiceLoss()
    focal_loss = FocalLoss()
    
    print(f"Dice Loss: {dice_loss(seg_logits, seg_targets).item():.4f}")
    print(f"Focal Loss: {focal_loss(cls_logits, cls_targets).item():.4f}")
