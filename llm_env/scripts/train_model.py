import sys
import os
import yaml
import torch
from pathlib import Path
from torch.utils.data import DataLoader

# Add project root to python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.embroidery_net import EmbroideryNet
from src.data.dataset import EmbroideryDataset
from src.training.train import Trainer

def train_model():
    # Load config
    config_path = project_root / "configs" / "train_8gb.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config for this test run
    config['data']['image_dir'] = str(project_root / "data" / "raw" / "png")
    config['data']['labels_dir'] = str(project_root / "data" / "processed" / "labels")
    config['data']['input_format'] = "png"
    config['training']['epochs'] = 2  # Short run for testing
    config['data']['batch_size'] = 2 # Small batch size for testing
    
    # Device selection with explicit fallback
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = 'cpu'
        print("GPU not found. Falling back to CPU.")
    
    config['training']['device'] = device

    # Create Datasets
    print("Initializing datasets...")
    train_dataset = EmbroideryDataset(
        image_dir=config['data']['image_dir'],
        labels_dir=config['data']['labels_dir'],
        image_size=config['data']['image_size'],
        split='train',
        input_format=config['data']['input_format']
    )
    
    val_dataset = EmbroideryDataset(
        image_dir=config['data']['image_dir'],
        labels_dir=config['data']['labels_dir'],
        image_size=config['data']['image_size'],
        split='val',
        input_format=config['data']['input_format']
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=0 # Set to 0 for debugging/compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    # Initialize Model
    print("Initializing model...")
    model = EmbroideryNet(
        backbone_name=config['model']['backbone'],
        pretrained=config['model']['pretrained'],
        feature_channels=config['model']['feature_channels'],
        num_stitch_types=config['model']['num_stitch_types'],
        max_colors=config['model']['max_colors'],
        max_density=config['model']['max_density'],
        enable_sequence_head=config['model']['enable_sequence_head'],
        image_size=config['data']['image_size']
    )
    
    # Initialize Trainer
    print("Starting training...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        device=device
    )
    
    # Run Training
    trainer.train()
    print("Training complete!")

if __name__ == "__main__":
    train_model()
