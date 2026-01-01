import sys
import os
from xml.parsers.expat import model
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import yaml
import torch
import argparse
from pathlib import Path
from torch.utils.data import DataLoader

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True
# Add project root to python path
project_root = Path(__file__).parent.parent
print(f"Project Root: {project_root}")
sys.path.append(str(project_root))

from src.models.embroidery_net import EmbroideryNet
from src.data.dataset import EmbroideryDataset
from src.training.train import Trainer



def train_model(args):
    # Load config
    config_path = project_root / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with args if provided
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['data']['batch_size'] = args.batch_size
        
    # Set paths
    config['data']['image_dir'] = str(project_root / "data" / "raw" / "png")
    config['data']['labels_dir'] = str(project_root / "data" / "processed" / "labels")
    config['data']['input_format'] = "png"
    
    # Device selection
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
    # Use num_workers from config or default to 0 for safety
    num_workers = config['data'].get('num_workers', 0)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=num_workers
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=num_workers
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
    # NEW: Convert to half precision on CPU to save 50% GPU memory immediately
    # Initialize Trainer
    print("Starting training...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        device=device,
        use_wandb=args.wandb
    )
    
    # Run Training
    trainer.train()
    print("Training complete!")

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Train Embroidery Model")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, help="Batch size")
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging")
    
    args = parser.parse_args()
    train_model(args)
