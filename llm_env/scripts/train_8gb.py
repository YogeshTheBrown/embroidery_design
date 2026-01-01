"""
Training script optimized for 8GB GPU.
Uses mixed precision (AMP) and gradient accumulation.
"""
import sys
import argparse
import yaml
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import time

# Add project root to python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.embroidery_net import EmbroideryNet
from src.data.dataset import EmbroideryDataset
from src.training.losses import MultiTaskLoss


def train_8gb():
    parser = argparse.ArgumentParser(description='Train on 8GB GPU')
    parser.add_argument('--epochs', type=int, default=None, help='Override epochs')
    parser.add_argument('--config', type=str, default='configs/8gb_gpu.yaml')
    args = parser.parse_args()
    
    # Load config
    config_path = project_root / args.config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.epochs:
        config['training']['epochs'] = args.epochs
    
    # Device setup
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. This script requires a GPU.")
        sys.exit(1)
    
    device = 'cuda'
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem:.1f}GB)")
    
    # Memory optimization settings
    torch.backends.cudnn.benchmark = True
    
    # Create Datasets
    print("Loading datasets...")
    train_dataset = EmbroideryDataset(
        image_dir=config['data']['image_dir'],
        labels_dir=config['data']['labels_dir'],
        image_size=config['data']['image_size'],
        split='train',
        augment=True,
        input_format=config['data']['input_format']
    )
    
    val_dataset = EmbroideryDataset(
        image_dir=config['data']['image_dir'],
        labels_dir=config['data']['labels_dir'],
        image_size=config['data']['image_size'],
        split='val',
        augment=False,
        input_format=config['data']['input_format']
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True,
        drop_last=True  # Important for batch norm with small batches
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    
    # Initialize Model
    print(f"Initializing model (backbone: {config['model']['backbone']})...")
    model = EmbroideryNet(
        backbone_name=config['model']['backbone'],
        pretrained=config['model']['pretrained'],
        feature_channels=config['model']['feature_channels'],
        num_stitch_types=config['model']['num_stitch_types'],
        max_colors=config['model']['max_colors'],
        max_density=config['model']['max_density'],
        enable_sequence_head=config['model']['enable_sequence_head'],
        image_size=config['data']['image_size']
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {trainable_params:,} trainable / {total_params:,} total")
    
    # Optimizer with separate LRs
    optimizer = torch.optim.AdamW(
        model.get_parameter_groups(
            backbone_lr=config['training']['backbone_lr'],
            head_lr=config['training']['head_lr']
        ),
        weight_decay=config['training']['weight_decay']
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config['training']['max_lr'],
        epochs=config['training']['epochs'],
        steps_per_epoch=len(train_loader) // config['training'].get('accumulation_steps', 1)
    )
    
    # Loss function
    criterion = MultiTaskLoss()
    
    # Mixed precision scaler
    use_amp = config['training'].get('use_amp', True)
    scaler = GradScaler() if use_amp else None
    accumulation_steps = config['training'].get('accumulation_steps', 1)
    
    print(f"\nTraining config:")
    print(f"  - Image size: {config['data']['image_size']}")
    print(f"  - Batch size: {config['data']['batch_size']} x {accumulation_steps} accumulation = {config['data']['batch_size'] * accumulation_steps} effective")
    print(f"  - Mixed precision: {use_amp}")
    print(f"  - Epochs: {config['training']['epochs']}")
    
    # Checkpoint dir
    checkpoint_dir = Path(config['training']['checkpoint_dir'])
    checkpoint_dir.mkdir(exist_ok=True)
    
    best_val_loss = float('inf')
    
    # Training loop
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50 + "\n")
    
    for epoch in range(config['training']['epochs']):
        start_time = time.time()
        
        # === TRAIN ===
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device, non_blocking=True)
            targets = {
                'stitch_type': batch['stitch_type'].to(device, non_blocking=True),
                'direction': batch['direction'].to(device, non_blocking=True),
                'density': batch['density'].to(device, non_blocking=True),
                'color': batch['color'].to(device, non_blocking=True)
            }
            
            # Forward pass with AMP
            if use_amp:
                with autocast():
                    outputs = model(images)
                    loss, task_losses = criterion(outputs, targets)
                    loss = loss / accumulation_steps
                
                scaler.scale(loss).backward()
            else:
                outputs = model(images)
                loss, task_losses = criterion(outputs, targets)
                loss = loss / accumulation_steps
                loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % accumulation_steps == 0:
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
            
            train_loss += loss.item() * accumulation_steps
            
            # Memory monitoring
            mem_used = torch.cuda.memory_allocated() / 1e9
            pbar.set_postfix({
                'loss': f'{loss.item() * accumulation_steps:.4f}',
                'mem': f'{mem_used:.1f}GB'
            })
        
        train_loss /= len(train_loader)
        
        # === VALIDATION ===
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]", leave=False):
                images = batch['image'].to(device, non_blocking=True)
                targets = {
                    'stitch_type': batch['stitch_type'].to(device, non_blocking=True),
                    'direction': batch['direction'].to(device, non_blocking=True),
                    'density': batch['density'].to(device, non_blocking=True),
                    'color': batch['color'].to(device, non_blocking=True)
                }
                
                if use_amp:
                    with autocast():
                        outputs = model(images)
                        loss, _ = criterion(outputs, targets)
                else:
                    outputs = model(images)
                    loss, _ = criterion(outputs, targets)
                
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Logging
        duration = time.time() - start_time
        mem_peak = torch.cuda.max_memory_allocated() / 1e9
        
        print(f"Epoch {epoch+1}/{config['training']['epochs']} "
              f"[{duration:.1f}s] | "
              f"Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | "
              f"Peak Mem: {mem_peak:.1f}GB")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config
            }, checkpoint_dir / 'best_model.pt')
            print(f"  → Saved best model (val_loss: {val_loss:.4f})")
        
        # Periodic checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pt')
        
        # Clear cache between epochs
        torch.cuda.empty_cache()
    
    print("\n" + "="*50)
    print(f"Training complete! Best val_loss: {best_val_loss:.4f}")
    print(f"Model saved to: {checkpoint_dir / 'best_model.pt'}")
    print("="*50)


if __name__ == "__main__":
    train_8gb()
