import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
from pathlib import Path
import wandb
from torch.amp import autocast, GradScaler # Added for AMP
import yaml
import sys
import os
from src.training.losses import MultiTaskLoss

from pathlib import Path

# Get the directory where train.py is located
current_dir = Path(__file__).resolve().parent 
# Navigate up to project root (from src/training/ to project_root/)
project_root = current_dir.parent.parent
config_path = project_root / "configs" / "default.yaml"

# Now open using the absolute path
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)


import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
from pathlib import Path
import wandb
from torch.amp import autocast, GradScaler 
import yaml
import sys
import os
from src.training.losses import MultiTaskLoss

class Trainer:
    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: str = 'cuda',
        use_wandb: bool = False
    ):
        self.config = config
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.use_wandb = use_wandb
        
        # 1. AMP & Precision Settings
        self.use_amp = config.get('use_amp', False)
        self.accumulation_steps = config.get('accumulation_steps', 1)
        self.use_amp = config.get('use_amp', False)
        self.accumulation_steps = config.get('accumulation_steps', 1)
        self.dtype = torch.float32 # Keep model in FP32 for AMP
        
        # Initialize GradScaler for AMP
        self.scaler = GradScaler('cuda', enabled=self.use_amp)

        if self.use_wandb:
            wandb.init(project="embroidery-ml", config=config, reinit=True)
        
        # 2. Memory-Safe Model Loading
        # Move model to device ONCE with the correct dtype immediately
        torch.cuda.empty_cache()
        self.model = model.to(device=self.device, dtype=self.dtype)
        
        # 3. Optimizer & Scheduler
        # Ensure we use self.model (which is now on GPU) to get parameters
        self.optimizer = optim.AdamW(
            self.model.get_parameter_groups(
                backbone_lr=config.get('backbone_lr', 1e-5),
                head_lr=config.get('head_lr', 1e-4)
            ),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config.get('max_lr', 1e-3),
            epochs=config.get('epochs', 50),
            steps_per_epoch=len(train_loader) // self.accumulation_steps
        )
        
        self.criterion = MultiTaskLoss()
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True)

    def _run_epoch(self, loader, is_train):
            if is_train: 
                self.model.train()
                # ENABLE Gradient Checkpointing to save VRAM
                # self.model.gradient_checkpointing_enable() 
            else: 
                self.model.eval()
                
            total_loss = 0
            self.optimizer.zero_grad(set_to_none=True) # Change 1: set_to_none=True
            
            pbar = tqdm(loader, desc="Train" if is_train else "Val", leave=False)
            
            for i, batch in enumerate(pbar):
                images = batch['image'].to(self.device, dtype=self.dtype, non_blocking=True)
                # Change 2: Handle targets carefully
                targets = {k: v.to(self.device, non_blocking=True) for k, v in batch.items() if k not in ['image', 'name']}
                
                with torch.set_grad_enabled(is_train):
                    with autocast('cuda', enabled=self.use_amp):
                        outputs = self.model(images, targets.get('sequence'))
                        loss, _ = self.criterion(outputs, targets)
                        loss = loss / self.accumulation_steps

                    if is_train:
                        self.scaler.scale(loss).backward()
                        
                        if (i + 1) % self.accumulation_steps == 0:
                            # Optional: Gradient Clipping helps stability with low batch sizes
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                            
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            self.optimizer.zero_grad(set_to_none=True)
                            self.scheduler.step()
                
                # Change 3: Detach loss to prevent memory leak
                total_loss += loss.detach().item() * self.accumulation_steps
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
                # Change 4: Manual cleanup for very tight VRAM
                if i % 100 == 0:
                    torch.cuda.empty_cache()
                
            return total_loss / len(loader), {}

    def train(self):
        """Main training loop."""
        print(f"Starting training on {self.device}...")
        best_val_loss = float('inf')
        
        epochs = self.config.get('epochs', 50)
        
        for epoch in range(1, epochs + 1):
            start_time = time.time()
            
            # Train
            train_loss, train_metrics = self._run_epoch(self.train_loader, is_train=True)
            
            # Validate
            val_loss, val_metrics = self._run_epoch(self.val_loader, is_train=False)
            
            # Logging
            duration = time.time() - start_time
            print(f"Epoch {epoch}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Time: {duration:.1f}s")
            
            if self.use_wandb:
                wandb.log({
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "epoch": epoch
                })
            
            # Save checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), self.checkpoint_dir / "best_model.pth")
                print("  -> Saved best model")
            
            # Save latest
            torch.save(self.model.state_dict(), self.checkpoint_dir / "latest_model.pth")
            
    def gradient_checkpointing_enable(self):
        # Placeholder or check if backbone supports it
        pass