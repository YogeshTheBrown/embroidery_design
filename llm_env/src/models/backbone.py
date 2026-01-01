"""
Backbone Networks for Embroidery ML.

Provides feature extractors (ConvNeXt, EfficientNet, ViT) that can be used
as the encoder in our multi-task segmentation model.
"""

from typing import List, Tuple, Optional, Dict
from collections import OrderedDict

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("Warning: PyTorch not installed")

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    print("Warning: timm not installed. Install with: pip install timm")


def get_backbone(
    name: str = 'convnext_base',
    pretrained: bool = True,
    features_only: bool = True,
    out_indices: Tuple[int, ...] = (0, 1, 2, 3)
) -> nn.Module:
    """
    Get a backbone network by name.
    
    Args:
        name: Model name (e.g., 'convnext_base', 'efficientnet_b4', 'swin_base')
        pretrained: Use ImageNet pretrained weights
        features_only: Return feature maps only (no classifier)
        out_indices: Which stages to return features from
    
    Returns:
        Backbone network module
    """
    if not HAS_TIMM:
        raise ImportError("timm is required for backbone networks")
    
    model = timm.create_model(
        name,
        pretrained=pretrained,
        features_only=features_only,
        out_indices=out_indices
    )
    
    return model


class ConvNeXtBackbone(nn.Module):
    """
    ConvNeXt backbone with FPN-style multi-scale features.
    
    Returns feature maps at 4 scales: 1/4, 1/8, 1/16, 1/32 of input resolution.
    """
    
    def __init__(
        self,
        variant: str = 'convnext_base',
        pretrained: bool = True,
        output_channels: int = 256
    ):
        super().__init__()
        
        if not HAS_TIMM:
            raise ImportError("timm required for ConvNeXtBackbone")
        
        # Create backbone
        self.backbone = timm.create_model(
            variant,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3)
        )
        
        # Get feature channels from backbone
        self.feature_info = self.backbone.feature_info
        in_channels_list = [info['num_chs'] for info in self.feature_info]
        
        # FPN lateral connections (reduce all features to output_channels)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, output_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])
        
        # FPN output convolutions
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1)
            for _ in in_channels_list
        ])
        
        self.output_channels = output_channels
        self.num_scales = len(in_channels_list)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            List of feature maps at different scales
        """
        # Get backbone features
        features = self.backbone(x)
        
        # Build FPN (top-down pathway)
        fpn_features = []
        
        # Start from highest level (smallest spatial size)
        prev_features = self.lateral_convs[-1](features[-1])
        fpn_features.append(self.fpn_convs[-1](prev_features))
        
        # Iterate through remaining levels (bottom-up in FPN)
        for i in range(len(features) - 2, -1, -1):
            lateral = self.lateral_convs[i](features[i])
            
            # Upsample previous features
            upsampled = F.interpolate(
                prev_features,
                size=lateral.shape[-2:],
                mode='nearest'
            )
            
            # Add lateral connection
            prev_features = lateral + upsampled
            fpn_features.append(self.fpn_convs[i](prev_features))
        
        # Reverse to get smallest-to-largest order
        fpn_features = fpn_features[::-1]
        
        return fpn_features


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet backbone with multi-scale feature extraction.
    """
    
    def __init__(
        self,
        variant: str = 'efficientnet_b4',
        pretrained: bool = True,
        output_channels: int = 256
    ):
        super().__init__()
        
        if not HAS_TIMM:
            raise ImportError("timm required for EfficientNetBackbone")
        
        # Create backbone
        self.backbone = timm.create_model(
            variant,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4)  # Skip stem, get 4 scales
        )
        
        # Get feature channels
        self.feature_info = self.backbone.feature_info
        in_channels_list = [info['num_chs'] for info in self.feature_info]
        
        # Projection layers
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, output_channels, kernel_size=1),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True)
            )
            for in_ch in in_channels_list
        ])
        
        self.output_channels = output_channels
        self.num_scales = len(in_channels_list)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass returning multi-scale features."""
        features = self.backbone(x)
        return [proj(feat) for proj, feat in zip(self.projections, features)]


class SwinBackbone(nn.Module):
    """
    Swin Transformer backbone for embroidery analysis.
    
    Good for capturing both local stitch details and global pattern structure.
    """
    
    def __init__(
        self,
        variant: str = 'swin_base_patch4_window7_224',
        pretrained: bool = True,
        output_channels: int = 256,
        img_size: int = 512
    ):
        super().__init__()
        
        if not HAS_TIMM:
            raise ImportError("timm required for SwinBackbone")
        
        # Create backbone with custom image size
        self.backbone = timm.create_model(
            variant,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=img_size
        )
        
        # Get feature channels
        self.feature_info = self.backbone.feature_info
        in_channels_list = [info['num_chs'] for info in self.feature_info]
        
        # Projection layers
        self.projections = nn.ModuleList([
            nn.Conv2d(in_ch, output_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])
        
        self.output_channels = output_channels
        self.num_scales = len(in_channels_list)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass."""
        features = self.backbone(x)
        return [proj(feat) for proj, feat in zip(self.projections, features)]


class SimpleBackbone(nn.Module):
    """
    Simple CNN backbone for testing/lightweight deployment.
    
    No pretrained weights needed - good for initial experiments.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        output_channels: int = 256,
        base_channels: int = 64
    ):
        super().__init__()
        
        # Simple encoder with 4 stages
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
        )
        
        self.stage4 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels * 4, base_channels * 8, 3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 8, base_channels * 8, 3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
        )
        
        # Project to output channels
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.projections = nn.ModuleList([
            nn.Conv2d(ch, output_channels, 1) for ch in channels
        ])
        
        self.output_channels = output_channels
        self.num_scales = 4
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass."""
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        
        features = [f1, f2, f3, f4]
        return [proj(feat) for proj, feat in zip(self.projections, features)]


# Registry of available backbones
BACKBONE_REGISTRY = {
    'convnext_tiny': lambda **kw: ConvNeXtBackbone('convnext_tiny', **kw),
    'convnext_small': lambda **kw: ConvNeXtBackbone('convnext_small', **kw),
    'convnext_base': lambda **kw: ConvNeXtBackbone('convnext_base', **kw),
    'convnext_large': lambda **kw: ConvNeXtBackbone('convnext_large', **kw),
    'efficientnet_b0': lambda **kw: EfficientNetBackbone('efficientnet_b0', **kw),
    'efficientnet_b4': lambda **kw: EfficientNetBackbone('efficientnet_b4', **kw),
    'efficientnet_b7': lambda **kw: EfficientNetBackbone('efficientnet_b7', **kw),
    'swin_tiny': lambda **kw: SwinBackbone('swin_tiny_patch4_window7_224', **kw),
    'swin_base': lambda **kw: SwinBackbone('swin_base_patch4_window7_224', **kw),
    'simple': lambda **kw: SimpleBackbone(**kw),
}


def create_backbone(name: str, **kwargs) -> nn.Module:
    """Create a backbone by name from the registry."""
    if name not in BACKBONE_REGISTRY:
        available = ', '.join(BACKBONE_REGISTRY.keys())
        raise ValueError(f"Unknown backbone: {name}. Available: {available}")
    
    return BACKBONE_REGISTRY[name](**kwargs)
