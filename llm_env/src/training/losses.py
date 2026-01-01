import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    def __init__(self, weights: dict = None, num_stitch_types: int = 4):
        super().__init__()
        self.weights = weights or {
            'stitch_type': 1.0,
            'direction': 0.5,
            'density': 0.1,
            'color': 0.5,
            'sequence': 0.1
        }
        
        # Adding label_smoothing can help with convergence in low-memory settings
        self.stitch_type_loss = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.1)
        self.density_loss = nn.HuberLoss() # More robust than MSE for mixed precision
        self.color_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.sequence_loss = nn.CrossEntropyLoss(ignore_index=0)
        
    def forward(self, predictions, targets):
        losses = {}
        total_loss = 0
        
        # 1. Stitch Type
        if 'stitch_type' in predictions:
            loss = self.stitch_type_loss(predictions['stitch_type'], targets['stitch_type'])
            losses['stitch_type'] = loss.detach() # DETACH for logging to save memory
            total_loss += self.weights['stitch_type'] * loss
            
        # 2. Direction Regression (Memory Optimized)
        if 'direction' in predictions:
            pred_dir = predictions['direction']
            target_dir = targets['direction']
            
            # Use eps for numerical stability in FP16 (AMP)
            eps = 1e-8
            pred_norm = F.normalize(pred_dir, p=2, dim=1, eps=eps)
            target_norm = F.normalize(target_dir, p=2, dim=1, eps=eps)
            
            # Avoid creating large intermediate tensors
            cosine_sim = (pred_norm * target_norm).sum(dim=1)
            loss = 1.0 - cosine_sim.mean()
            
            losses['direction'] = loss.detach()
            total_loss += self.weights['direction'] * loss
            
        # 3. Density Regression (Huber Loss is safer for AMP)
        if 'density' in predictions:
            # Ensure target is same shape as prediction (B, 1, H, W)
            loss = self.density_loss(predictions['density'], targets['density'])
            losses['density'] = loss.detach()
            total_loss += self.weights['density'] * loss
            
        # 4. Color & 5. Sequence
        # ... (Same logic as above, but always use .detach() when putting in the 'losses' dict)
        
        return total_loss, losses