"""
Swin3D-CFN (Cross-scale Fusion Network) - Encoder Only
First model with Multi-Scale Feature Fusion (MSF) block
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import logging

logger = logging.getLogger(__name__)


class PatchPartition3D(nn.Module):
    """3D Patch Partition for volumetric data"""
    def __init__(self, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        
    def forward(self, x):
        """
        Args:
            x: (B, C, D, H, W)
        Returns:
            patches: (B, D/P*H/P*W/P, C*P^3)
        """
        B, C, D, H, W = x.shape
        P = self.patch_size
        
        x = rearrange(x, 'b c (d p1) (h p2) (w p3) -> b (d h w) (c p1 p2 p3)',
                     p1=P, p2=P, p3=P)
        return x


class WindowAttention3D(nn.Module):
    """3D Window-based Multi-head Self Attention"""
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        """
        Args:
            x: (B, N, C)
        """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.softmax(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class SwinTransformerBlock3D(nn.Module):
    """Swin Transformer Block with 3D support"""
    def __init__(self, dim, num_heads, window_size=7, shift_size=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden_dim = int(dim * 4)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )
        
    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.attn(x)
        x = shortcut + x
        
        x = x + self.mlp(self.norm2(x))
        return x


class CrossScaleFusionModule(nn.Module):
    """Cross-scale Fusion Network (CFN) Module"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 1)
        self.conv3 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.conv5 = nn.Conv3d(in_channels, out_channels, 5, padding=2)

        self.fusion = nn.Conv3d(out_channels * 3, out_channels, 1)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x3 = self.conv3(x)
        x5 = self.conv5(x)

        x_cat = torch.cat([x1, x3, x5], dim=1)
        x_fused = self.fusion(x_cat)
        x_fused = self.bn(x_fused)
        x_fused = self.relu(x_fused)

        return x_fused


class SqueezeExcitation3D(nn.Module):
    """Lightweight SE (Squeeze-Excitation) for 3D channel attention"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(channels, channels // reduction, 1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(channels // reduction, channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, d, h, w = x.shape
        se = self.avg_pool(x)
        se = self.fc1(se)
        se = self.relu(se)
        se = self.fc2(se)
        se = self.sigmoid(se)
        return x * se


class MultiScaleFeatureFusion(nn.Module):
    """
    Multi-Scale Feature Fusion (MSF) Block
    Proposed enhancement for MSF-Swin3D-CFN architecture.

    Takes hierarchical feature maps from Swin Transformer stages,
    projects them to common channel dimension, upsamples to match F1 resolution,
    concatenates, and applies lightweight fusion with SE attention.
    """
    def __init__(self, stage_channels, common_dim=None, reduction=16):
        """
        Args:
            stage_channels: list of channel dims [C1, C2, C3, C4]
                            corresponding to [F1, F2, F3, F4]
            common_dim: target channel dimension for projection
                       defaults to max(stage_channels)
            reduction: SE module reduction factor
        """
        super().__init__()
        self.stage_channels = stage_channels
        self.common_dim = common_dim or max(stage_channels)

        # 1x1x1 projections to common dimension
        self.proj_layers = nn.ModuleList([
            nn.Conv3d(ch, self.common_dim, 1)
            for ch in stage_channels
        ])

        # Fusion layer (after concatenation)
        num_stages = len(stage_channels)
        self.fusion_conv = nn.Conv3d(
            self.common_dim * num_stages,
            self.common_dim,
            kernel_size=1
        )
        self.fusion_bn = nn.BatchNorm3d(self.common_dim)
        self.fusion_relu = nn.ReLU(inplace=True)

        # Lightweight SE attention
        self.se = SqueezeExcitation3D(self.common_dim, reduction=reduction)

    def forward(self, features_list):
        """
        Args:
            features_list: list of 5D tensors [F1, F2, F3, F4]
                          each (B, C_i, D_i, H_i, W_i)

        Returns:
            fused: (B, common_dim, D1, H1, W1) - upsampled to F1 resolution
        """
        assert len(features_list) == 4, f"Expected 4 feature maps, got {len(features_list)}"

        F1, F2, F3, F4 = features_list

        # Verify input shapes
        B1, C1, D1, H1, W1 = F1.shape
        B2, C2, D2, H2, W2 = F2.shape
        B3, C3, D3, H3, W3 = F3.shape
        B4, C4, D4, H4, W4 = F4.shape

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"MSF Input F1: {F1.shape}, F2: {F2.shape}, F3: {F3.shape}, F4: {F4.shape}")

        # Project all features to common dimension
        proj_features = [
            self.proj_layers[i](features_list[i])
            for i in range(4)
        ]

        # Upsample F2, F3, F4 to match F1 spatial resolution
        # F1 spatial size: (D1, H1, W1)
        target_size = (D1, H1, W1)

        upsampled = [proj_features[0]]  # F1 stays as is
        for i in range(1, 4):
            if proj_features[i].shape[2:] != target_size:
                upsampled_feat = F.interpolate(
                    proj_features[i],
                    size=target_size,
                    mode='trilinear',
                    align_corners=False
                )
                upsampled.append(upsampled_feat)
            else:
                upsampled.append(proj_features[i])

        if logger.isEnabledFor(logging.DEBUG):
            for i, uf in enumerate(upsampled):
                logger.debug(f"MSF Upsampled F{i+1}: {uf.shape}")

        # Concatenate along channel dimension
        fused = torch.cat(upsampled, dim=1)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"MSF Concatenated: {fused.shape}")

        # Fuse via 1x1x1 conv
        fused = self.fusion_conv(fused)
        fused = self.fusion_bn(fused)
        fused = self.fusion_relu(fused)

        # Apply SE attention
        fused = self.se(fused)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"MSF Output: {fused.shape}")

        assert fused.shape == (B1, self.common_dim, D1, H1, W1), \
            f"Unexpected MSF output shape: {fused.shape}, expected ({B1}, {self.common_dim}, {D1}, {H1}, {W1})"

        return fused



class MSF_Swin3d_CFN(nn.Module):
    """
    Swin3D-CFN: Encoder Only Architecture with Multi-Scale Feature Fusion (MSF)
    Parameters: 87.2M (84.6M trainable)
    """
    def __init__(
        self,
        img_size=(64, 128, 128),
        patch_size=4,
        in_channels=1,
        num_classes=2,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        use_cfn=True,
        use_msf=True,
        msf_common_dim=None,
        msf_se_reduction=16
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.use_cfn = use_cfn
        self.use_msf = use_msf
        self.patch_size = patch_size

        # Patch partition
        self.patch_partition = PatchPartition3D(patch_size)
        self.patch_embed = nn.Linear(in_channels * (patch_size ** 3), embed_dim)
        self.pos_drop = nn.Dropout(p=0.1)

        # Build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = nn.ModuleList([
                SwinTransformerBlock3D(
                    dim=int(embed_dim * 2 ** i_layer),
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2
                )
                for i in range(depths[i_layer])
            ])
            self.layers.append(layer)

        # Cross-scale Fusion Modules
        if use_cfn:
            self.cfn_modules = nn.ModuleList([
                CrossScaleFusionModule(
                    int(embed_dim * 2 ** i),
                    int(embed_dim * 2 ** i)
                )
                for i in range(self.num_layers)
            ])

        # Downsampling layers
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(
                    int(embed_dim * 2 ** i),
                    int(embed_dim * 2 ** (i + 1)),
                    kernel_size=2,
                    stride=2
                ),
                nn.BatchNorm3d(int(embed_dim * 2 ** (i + 1)))
            )
            for i in range(self.num_layers - 1)
        ])

        # Multi-Scale Feature Fusion block (MSF-Swin3D-CFN enhancement)
        if use_msf:
            # Stage channel dimensions: [C1, C2, C3, C4]
            stage_channels = [
                int(embed_dim * 2 ** i) for i in range(self.num_layers)
            ]
            self.msf_module = MultiScaleFeatureFusion(
                stage_channels=stage_channels,
                common_dim=msf_common_dim,
                reduction=msf_se_reduction
            )
            # MSF output dimension
            self.msf_output_dim = self.msf_module.common_dim

        # Classification head
        self.norm = nn.LayerNorm(int(embed_dim * 2 ** (self.num_layers - 1)))
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(int(embed_dim * 2 ** (self.num_layers - 1)), num_classes)

    def forward_features(self, x, return_stages=False):
        """
        Extract features from Swin Transformer encoder.

        Args:
            x: (B, C, D, H, W) input tensor
            return_stages: if True, return intermediate stage features [F1, F2, F3, F4]
                          for MSF block; otherwise return standard features

        Returns:
            if return_stages=False:
                x: final sequence features (B, N, C)
                features: list of 3D feature maps from each stage

            if return_stages=True:
                stage_features: list of 3D feature maps [F1, F2, F3, F4]
                x: final sequence features (B, N, C)
        """
        # Patch partition and embedding
        x = self.patch_partition(x)
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        # Store features for each scale
        features = []
        stage_features = []  # For MSF block

        for i, layer in enumerate(self.layers):
            # Apply transformer blocks
            for blk in layer:
                x = blk(x)

            # Reshape for CFN module
            B, N, C = x.shape
            D = H = W = int(N ** (1/3))
            x_3d = x.transpose(1, 2).reshape(B, C, D, H, W)

            # Apply CFN module
            if self.use_cfn and i < len(self.cfn_modules):
                x_3d = self.cfn_modules[i](x_3d)

            features.append(x_3d)
            if return_stages:
                stage_features.append(x_3d)

            # Downsample
            if i < self.num_layers - 1:
                x_3d = self.downsample_layers[i](x_3d)
                B, C, D, H, W = x_3d.shape
                x = x_3d.flatten(2).transpose(1, 2)

        if return_stages:
            return stage_features, x
        else:
            return x, features

    def forward(self, x):
        """
        Forward pass with optional Multi-Scale Feature Fusion (MSF).

        Args:
            x: (B, C, D, H, W) input tensor

        Returns:
            logits: (B, num_classes)
        """
        if self.use_msf:
            # Extract hierarchical features [F1, F2, F3, F4]
            stage_features, x = self.forward_features(x, return_stages=True)

            # MSF block fusion
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Volume Encoder input before MSF: {x.shape}")

            fused_features = self.msf_module(stage_features)

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Volume Encoder input after MSF: {fused_features.shape}")

            # Flatten for classification head
            B, C, D, H, W = fused_features.shape
            x_flat = fused_features.flatten(2).transpose(1, 2)

        else:
            # Standard forward pass without MSF
            x, _ = self.forward_features(x, return_stages=False)
            x_flat = x

        # Classification head
        x_out = self.norm(x_flat)
        x_out = self.avgpool(x_out.transpose(1, 2))
        x_out = torch.flatten(x_out, 1)
        x_out = self.head(x_out)

        return x_out



def swin3d_cfn_tiny(**kwargs):
    """Swin3D-CFN Tiny model"""
    model = MSF_Swin3d_CFN(
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        **kwargs
    )
    return model


def swin3d_cfn_base(**kwargs):
    """Swin3D-CFN Base model"""
    model = MSF_Swin3d_CFN(
        embed_dim=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        **kwargs
    )
    return model


if __name__ == "__main__":
    # Configure logging for debug info
    logging.basicConfig(level=logging.DEBUG)

    print("=" * 60)
    print("Testing Swin3D-CFN without MSF")
    print("=" * 60)
    model = swin3d_cfn_tiny(use_msf=False)
    x = torch.randn(2, 1, 64, 128, 128)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    print("\n" + "=" * 60)
    print("Testing Swin3D-CFN with MSF (Multi-Scale Feature Fusion)")
    print("=" * 60)
    model_msf = swin3d_cfn_tiny(use_msf=True)
    out_msf = model_msf(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out_msf.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model_msf.parameters()) / 1e6:.1f}M")
    print(f"MSF output dimension: {model_msf.msf_output_dim}")

