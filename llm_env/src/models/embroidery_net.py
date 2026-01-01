"""
EmbroideryNet - Full Multi-Task Model for Embroidery ML.

Combines backbone encoder with multiple prediction heads:
- Stitch type segmentation
- Direction regression
- Density estimation
- Color segmentation
- (Optional) Sequence decoding
"""

from typing import Dict, List, Optional, Tuple, Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .backbone import create_backbone, ConvNeXtBackbone, SimpleBackbone
from .heads import (
    StitchTypeHead,
    DirectionHead,
    DensityHead,
    ColorHead,
    SequenceHead
)


class EmbroideryNet(nn.Module):
    """
    Multi-task network for embroidery analysis.
    
    Architecture:
        Input Image → Backbone → Multi-scale Features → Multiple Heads
                                        ↓
            ┌──────────────┬──────────────┬──────────────┬──────────────┐
            ↓              ↓              ↓              ↓              ↓
        StitchType    Direction      Density        Color        Sequence
           Head          Head          Head          Head          Head
            ↓              ↓              ↓              ↓              ↓
        (B,4,H,W)     (B,2,H,W)     (B,H,W)      (B,C,H,W)     (B,L,V)
    """
    
    def __init__(
        self,
        backbone_name: str = 'convnext_base',
        pretrained: bool = True,
        feature_channels: int = 256,
        num_stitch_types: int = 4,
        max_colors: int = 16,
        max_density: float = 10.0,
        enable_sequence_head: bool = False,
        sequence_vocab_size: int = 512,
        sequence_max_length: int = 10000,
        image_size: int = 512
    ):
        """
        Args:
            backbone_name: Name of backbone architecture
            pretrained: Use pretrained weights for backbone
            feature_channels: Number of channels in FPN features
            num_stitch_types: Number of stitch type classes (4: none, fill, satin, running)
            max_colors: Maximum number of thread colors
            max_density: Maximum stitch density value
            enable_sequence_head: Whether to include sequence decoder
            sequence_vocab_size: Vocabulary size for sequence tokens
            sequence_max_length: Maximum sequence length
            image_size: Input image size
        """
        super().__init__()
        
        self.image_size = image_size
        self.enable_sequence_head = enable_sequence_head
        
        # Create backbone
        if backbone_name == 'simple':
            self.backbone = SimpleBackbone(
                output_channels=feature_channels
            )
        else:
            self.backbone = create_backbone(
                backbone_name,
                pretrained=pretrained,
                output_channels=feature_channels
            )
        
        num_scales = self.backbone.num_scales
        
        # Create prediction heads
        self.stitch_type_head = StitchTypeHead(
            in_channels=feature_channels,
            num_classes=num_stitch_types,
            num_scales=num_scales
        )
        
        self.direction_head = DirectionHead(
            in_channels=feature_channels,
            num_scales=num_scales
        )
        
        self.density_head = DensityHead(
            in_channels=feature_channels,
            max_density=max_density,
            num_scales=num_scales
        )
        
        self.color_head = ColorHead(
            in_channels=feature_channels,
            max_colors=max_colors,
            num_scales=num_scales
        )
        
        # Optional sequence head
        if enable_sequence_head:
            self.sequence_head = SequenceHead(
                in_channels=feature_channels,
                vocab_size=sequence_vocab_size,
                max_seq_length=sequence_max_length
            )
        else:
            self.sequence_head = None
    
    def forward(
        self,
        images: torch.Tensor,
        target_tokens: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            images: Input images (B, 3, H, W)
            target_tokens: Target sequence for sequence head training (B, L)
            
        Returns:
            Dictionary with predictions:
                - stitch_type: (B, num_classes, H, W) logits
                - direction: (B, 2, H, W) sin/cos values
                - density: (B, H, W) density values
                - color: (B, max_colors, H, W) logits
                - sequence: (B, L, vocab_size) logits (if enabled)
        """
        B, C, H, W = images.shape
        target_size = (H, W)
        
        # Extract features
        features = self.backbone(images)
        
        # Predict all outputs
        outputs = {
            'stitch_type': self.stitch_type_head(features, target_size),
            'direction': self.direction_head(features, target_size),
            'density': self.density_head(features, target_size),
            'color': self.color_head(features, target_size)
        }
        
        # Sequence head (optional)
        if self.enable_sequence_head and self.sequence_head is not None:
            outputs['sequence'] = self.sequence_head(features, target_tokens)
        
        return outputs
    
    def predict(
        self,
        images: torch.Tensor,
        generate_sequence: bool = False,
        max_sequence_length: int = 1000
    ) -> Dict[str, torch.Tensor]:
        """
        Inference-mode prediction with post-processing.
        
        Returns:
            Dictionary with predictions (class indices, not logits):
                - stitch_type: (B, H, W) class indices
                - direction: (B, H, W) angle in radians
                - density: (B, H, W) density values
                - color: (B, H, W) color indices
                - sequence: (B, L) token sequence (if enabled)
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(images)
            
            # Convert logits to predictions
            predictions = {
                'stitch_type': outputs['stitch_type'].argmax(dim=1),  # (B, H, W)
                'direction': torch.atan2(
                    outputs['direction'][:, 0],
                    outputs['direction'][:, 1]
                ),  # (B, H, W) angle in radians
                'density': outputs['density'],  # Already (B, H, W)
                'color': outputs['color'].argmax(dim=1)  # (B, H, W)
            }
            
            # Generate sequence if requested
            if generate_sequence and self.sequence_head is not None:
                predictions['sequence'] = self.sequence_head(
                    self.backbone(images),
                    max_length=max_sequence_length
                )
        
        return predictions
    
    def get_parameter_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4
    ) -> List[Dict[str, Any]]:
        """
        Get parameter groups with different learning rates.
        
        Useful for fine-tuning: lower LR for pretrained backbone.
        """
        backbone_params = list(self.backbone.parameters())
        head_params = []
        
        for head in [self.stitch_type_head, self.direction_head,
                     self.density_head, self.color_head]:
            head_params.extend(list(head.parameters()))
        
        if self.sequence_head is not None:
            head_params.extend(list(self.sequence_head.parameters()))
        
        return [
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': head_params, 'lr': head_lr}
        ]
    
    def freeze_backbone(self):
        """Freeze backbone parameters (for transfer learning)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class EmbroideryNetLite(nn.Module):
    """
    Lightweight version for faster inference.
    
    Uses SimpleBackbone and smaller heads.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        feature_channels: int = 128,
        num_stitch_types: int = 4,
        max_colors: int = 16,
        image_size: int = 512
    ):
        super().__init__()
        
        self.image_size = image_size
        
        # Simple backbone
        self.backbone = SimpleBackbone(
            in_channels=in_channels,
            output_channels=feature_channels,
            base_channels=32
        )
        
        # Lighter heads
        self.stitch_type_head = StitchTypeHead(
            in_channels=feature_channels,
            hidden_channels=64,
            num_classes=num_stitch_types,
            num_scales=4
        )
        
        self.direction_head = DirectionHead(
            in_channels=feature_channels,
            hidden_channels=64,
            num_scales=4
        )
        
        self.density_head = DensityHead(
            in_channels=feature_channels,
            hidden_channels=64,
            num_scales=4
        )
        
        self.color_head = ColorHead(
            in_channels=feature_channels,
            hidden_channels=64,
            max_colors=max_colors,
            num_scales=4
        )
    
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        B, C, H, W = images.shape
        target_size = (H, W)
        
        features = self.backbone(images)
        
        return {
            'stitch_type': self.stitch_type_head(features, target_size),
            'direction': self.direction_head(features, target_size),
            'density': self.density_head(features, target_size),
            'color': self.color_head(features, target_size)
        }


def create_model(
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> EmbroideryNet:
    """
    Create an EmbroideryNet model from config.
    
    Args:
        config: Configuration dictionary
        **kwargs: Override config values
        
    Returns:
        EmbroideryNet model
    """
    default_config = {
        'backbone_name': 'convnext_base',
        'pretrained': True,
        'feature_channels': 256,
        'num_stitch_types': 4,
        'max_colors': 16,
        'max_density': 10.0,
        'enable_sequence_head': False,
        'image_size': 512
    }
    
    if config:
        default_config.update(config)
    default_config.update(kwargs)
    
    return EmbroideryNet(**default_config)


if __name__ == "__main__":
    # Test model creation and forward pass
    print("Testing EmbroideryNet...")
    
    # Create model
    model = EmbroideryNet(
        backbone_name='simple',  # Use simple backbone for testing
        pretrained=False,
        feature_channels=128,
        image_size=256
    )
    
    # Test forward pass
    x = torch.randn(2, 3, 256, 256)
    outputs = model(x)
    
    print(f"Input shape: {x.shape}")
    print("Output shapes:")
    for key, value in outputs.items():
        print(f"  {key}: {value.shape}")
    
    # Test prediction mode
    predictions = model.predict(x)
    print("\nPrediction shapes:")
    for key, value in predictions.items():
        print(f"  {key}: {value.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
