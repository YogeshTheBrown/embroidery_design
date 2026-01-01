"""
Multi-Task Prediction Heads for Embroidery ML.

Each head takes multi-scale features and predicts a specific output:
- StitchTypeHead: Semantic segmentation of stitch types
- DirectionHead: Per-pixel stitch direction (sin θ, cos θ)
- DensityHead: Per-pixel stitch density regression
- ColorHead: Per-pixel thread color segmentation
"""

from typing import List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class FeatureFusion(nn.Module):
    """Fuse multi-scale features into a single feature map."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_scales: int = 4,
        target_size: Optional[Tuple[int, int]] = None
    ):
        super().__init__()
        
        self.target_size = target_size
        
        # Fusion convolution
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * num_scales, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """Fuse features by upsampling all to largest size and concatenating."""
        if self.target_size is not None:
            target_h, target_w = self.target_size
        else:
            # Use largest feature map size
            target_h = max(f.shape[2] for f in features)
            target_w = max(f.shape[3] for f in features)
        
        # Upsample all to target size
        upsampled = []
        for feat in features:
            if feat.shape[2] != target_h or feat.shape[3] != target_w:
                feat = F.interpolate(
                    feat,
                    size=(target_h, target_w),
                    mode='bilinear',
                    align_corners=False
                )
            upsampled.append(feat)
        
        # Concatenate and fuse
        fused = torch.cat(upsampled, dim=1)
        return self.fusion(fused)


class StitchTypeHead(nn.Module):
    """
    Stitch Type Segmentation Head.
    
    Predicts per-pixel stitch type: NONE (0), FILL (1), SATIN (2), RUNNING (3)
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_channels: int = 128,
        num_classes: int = 4,
        num_scales: int = 4
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Feature fusion
        self.fusion = FeatureFusion(
            in_channels=in_channels,
            out_channels=hidden_channels,
            num_scales=num_scales
        )
        
        # Segmentation head
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(hidden_channels, num_classes, 1)
        )
    
    def forward(
        self,
        features: List[torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Args:
            features: Multi-scale feature maps from backbone
            target_size: Output size (H, W), defaults to input image size
            
        Returns:
            Logits of shape (B, num_classes, H, W)
        """
        # Fuse features
        fused = self.fusion(features)
        
        # Predict
        logits = self.head(fused)
        
        # Upsample to target size
        if target_size is not None:
            logits = F.interpolate(
                logits,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        
        return logits


class DirectionHead(nn.Module):
    """
    Direction Regression Head.
    
    Predicts per-pixel stitch direction as (sin θ, cos θ) to handle wraparound.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_channels: int = 128,
        num_scales: int = 4
    ):
        super().__init__()
        
        # Feature fusion
        self.fusion = FeatureFusion(
            in_channels=in_channels,
            out_channels=hidden_channels,
            num_scales=num_scales
        )
        
        # Direction head - outputs (sin θ, cos θ)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 2, 1),
            nn.Tanh()  # Output in [-1, 1] for sin/cos
        )
    
    def forward(
        self,
        features: List[torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Returns:
            Direction tensor of shape (B, 2, H, W) with (sin θ, cos θ)
        """
        fused = self.fusion(features)
        direction = self.head(fused)
        
        if target_size is not None:
            direction = F.interpolate(
                direction,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        
        return direction


class DensityHead(nn.Module):
    """
    Density Regression Head.
    
    Predicts per-pixel stitch density (stitches per unit area).
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_channels: int = 128,
        num_scales: int = 4,
        max_density: float = 10.0
    ):
        super().__init__()
        
        self.max_density = max_density
        
        # Feature fusion
        self.fusion = FeatureFusion(
            in_channels=in_channels,
            out_channels=hidden_channels,
            num_scales=num_scales
        )
        
        # Density head - single channel output
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
            nn.Sigmoid()  # Output in [0, 1], scale to [0, max_density]
        )
    
    def forward(
        self,
        features: List[torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Returns:
            Density tensor of shape (B, 1, H, W)
        """
        fused = self.fusion(features)
        density = self.head(fused) * self.max_density
        
        if target_size is not None:
            density = F.interpolate(
                density,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        
        return density.squeeze(1)  # (B, H, W)


class ColorHead(nn.Module):
    """
    Color Segmentation Head.
    
    Predicts per-pixel thread color assignment.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_channels: int = 128,
        max_colors: int = 16,
        num_scales: int = 4
    ):
        super().__init__()
        
        self.max_colors = max_colors
        
        # Feature fusion
        self.fusion = FeatureFusion(
            in_channels=in_channels,
            out_channels=hidden_channels,
            num_scales=num_scales
        )
        
        # Color segmentation head
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(hidden_channels, max_colors, 1)
        )
    
    def forward(
        self,
        features: List[torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Returns:
            Color logits of shape (B, max_colors, H, W)
        """
        fused = self.fusion(features)
        logits = self.head(fused)
        
        if target_size is not None:
            logits = F.interpolate(
                logits,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        
        return logits


class SequenceHead(nn.Module):
    """
    Sequence Decoder Head (Optional).
    
    Decodes image features into stitch sequence tokens.
    Uses transformer decoder for autoregressive generation.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        vocab_size: int = 512,  # 10 commands + 502 coordinate bins
        max_seq_length: int = 10000
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        
        # Project image features to decoder dimension
        self.feature_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Flatten(2),  # (B, C, 256)
            nn.Linear(in_channels, hidden_dim)
        )
        
        # Positional embedding for sequence
        self.pos_embedding = nn.Embedding(max_seq_length, hidden_dim)
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, vocab_size)
    
    def forward(
        self,
        features: List[torch.Tensor],
        target_tokens: Optional[torch.Tensor] = None,
        max_length: int = 1000
    ) -> torch.Tensor:
        """
        Args:
            features: Backbone features
            target_tokens: Target sequence for teacher forcing (B, L)
            max_length: Max generation length for inference
            
        Returns:
            Logits of shape (B, L, vocab_size)
        """
        # Get image encoding (use highest resolution features)
        img_features = features[0]  # (B, C, H, W)
        B = img_features.shape[0]
        
        # Project to decoder space
        memory = self.feature_proj(img_features)  # (B, 256, hidden_dim)
        memory = memory.transpose(1, 2)  # (B, hidden_dim, 256) -> need (B, 256, hidden_dim)
        
        if target_tokens is not None:
            # Teacher forcing during training
            L = target_tokens.shape[1]
            
            # Embed tokens
            token_emb = self.token_embedding(target_tokens)  # (B, L, hidden_dim)
            
            # Add positional embedding
            positions = torch.arange(L, device=target_tokens.device)
            pos_emb = self.pos_embedding(positions).unsqueeze(0)
            tgt = token_emb + pos_emb
            
            # Create causal mask
            causal_mask = nn.Transformer.generate_square_subsequent_mask(L).to(tgt.device)
            
            # Decode
            decoded = self.decoder(tgt, memory, tgt_mask=causal_mask)
            logits = self.output_proj(decoded)
            
            return logits
        else:
            # Autoregressive generation (inference)
            return self._generate(memory, max_length)
    
    def _generate(
        self,
        memory: torch.Tensor,
        max_length: int
    ) -> torch.Tensor:
        """Autoregressive generation."""
        B = memory.shape[0]
        device = memory.device
        
        # Start with BOS token (use 0)
        tokens = torch.zeros((B, 1), dtype=torch.long, device=device)
        
        for i in range(max_length - 1):
            # Embed current tokens
            token_emb = self.token_embedding(tokens)
            positions = torch.arange(tokens.shape[1], device=device)
            pos_emb = self.pos_embedding(positions).unsqueeze(0)
            tgt = token_emb + pos_emb
            
            # Decode
            causal_mask = nn.Transformer.generate_square_subsequent_mask(
                tokens.shape[1]
            ).to(device)
            decoded = self.decoder(tgt, memory, tgt_mask=causal_mask)
            
            # Get next token
            logits = self.output_proj(decoded[:, -1, :])
            next_token = logits.argmax(dim=-1, keepdim=True)
            
            # Append
            tokens = torch.cat([tokens, next_token], dim=1)
            
            # Check for END token (use 8 for END)
            if (next_token == 8).all():
                break
        
        return tokens


class ASPPModule(nn.Module):
    """
    Atrous Spatial Pyramid Pooling module.
    
    Captures multi-scale context, useful for segmentation tasks.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rates: Tuple[int, ...] = (6, 12, 18)
    ):
        super().__init__()
        
        modules = []
        
        # 1x1 convolution
        modules.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        )
        
        # Atrous convolutions at different rates
        for rate in rates:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, out_channels, 3,
                        padding=rate, dilation=rate, bias=False
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        
        # Global average pooling
        modules.append(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        )
        
        self.convs = nn.ModuleList(modules)
        
        # Fusion
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (2 + len(rates)), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        res = []
        for conv in self.convs[:-1]:
            res.append(conv(x))
        
        # Global pooling branch - upsample to input size
        global_feat = self.convs[-1](x)
        global_feat = F.interpolate(
            global_feat, size=x.shape[-2:],
            mode='bilinear', align_corners=False
        )
        res.append(global_feat)
        
        return self.project(torch.cat(res, dim=1))
