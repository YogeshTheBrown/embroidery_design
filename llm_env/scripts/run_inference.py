import sys
import os
import yaml
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt

# Add project root to python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.embroidery_net import EmbroideryNet
from src.inference.generator import EmbroideryGenerator
from src.data.dst_parser import StitchSequence

def run_inference(image_path: str, checkpoint_path: str, output_path: str):
    # 1. Load Config & Model
    config_path = project_root / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    model = EmbroideryNet(
        backbone_name=config['model']['backbone'],
        pretrained=False, # No need to download pretrained weights, we load checkpoint
        feature_channels=config['model']['feature_channels'],
        num_stitch_types=config['model']['num_stitch_types'],
        max_colors=config['model']['max_colors'],
        max_density=config['model']['max_density'],
        enable_sequence_head=config['model']['enable_sequence_head'],
        image_size=config['data']['image_size']
    )
    
    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 2. Load and Preprocess Image
    print(f"Loading image from {image_path}...")
    image_size = config['data']['image_size']
    
    original_image = Image.open(image_path).convert('RGB')
    original_w, original_h = original_image.size
    
    # Resize for model
    transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    img_np = np.array(original_image)
    transformed = transform(image=img_np)
    input_tensor = transformed['image'].unsqueeze(0).to(device)
    
    # 3. Run Inference
    print("Running inference...")
    with torch.no_grad():
        outputs = model(input_tensor)
        
    # 4. Process Outputs
    # Stitch Type: (B, 4, H, W) -> (H, W)
    stitch_type_logits = outputs['stitch_type'][0]
    stitch_type_map = torch.argmax(stitch_type_logits, dim=0).cpu().numpy()
    
    # Direction: (B, 2, H, W) -> (2, H, W)
    direction_map = outputs['direction'][0].cpu().numpy()
    
    # Density: (B, H, W) -> (H, W)
    density_map = outputs['density'][0].cpu().numpy()
    
    # Color: (B, C, H, W) -> (H, W)
    color_logits = outputs['color'][0]
    color_map = torch.argmax(color_logits, dim=0).cpu().numpy()
    
    # 5. Generate Stitches
    print("Generating stitches...")
    generator = EmbroideryGenerator(image_size=image_size)
    
    # Scale factor to convert 512px back to original physical size (approx)
    # Assuming 512px = 100mm (1000 units) for standard view
    scale_factor = 1000.0 / image_size 
    
    sequence = generator.generate(
        stitch_type_map,
        direction_map,
        density_map,
        color_map,
        scale_factor=scale_factor
    )
    
    # 6. Save Output
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save DST
    # We need pyembroidery to write DST, but our StitchSequence doesn't have a direct write method yet
    # We can use pyembroidery directly or add a method to StitchSequence
    # For now, let's use pyembroidery here
    try:
        import pyembroidery
        pattern = pyembroidery.EmbPattern()
        
        for s in sequence.stitches:
            # Map our enum back to pyembroidery constants
            if s.command.name == 'STITCH': cmd = pyembroidery.STITCH
            elif s.command.name == 'JUMP': cmd = pyembroidery.JUMP
            elif s.command.name == 'TRIM': cmd = pyembroidery.TRIM
            elif s.command.name == 'COLOR_CHANGE': cmd = pyembroidery.COLOR_CHANGE
            elif s.command.name == 'STOP': cmd = pyembroidery.STOP
            elif s.command.name == 'END': cmd = pyembroidery.END
            else: cmd = pyembroidery.STITCH
            
            pattern.add_stitch_absolute(cmd, s.x, s.y)
            
        pyembroidery.write(pattern, str(output_path))
        print(f"Saved generated design to {output_path}")
        
    except ImportError:
        print("Error: pyembroidery not installed. Cannot save DST.")
    except Exception as e:
        print(f"Error saving DST: {e}")

    # Visualize results (Optional)
    visualize_results(img_np, stitch_type_map, color_map, output_path.with_suffix('.png'))

def visualize_results(image, stitch_type, color_map, save_path):
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Input Image")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(stitch_type)
    plt.title("Predicted Stitch Types")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(color_map, cmap='tab20')
    plt.title("Predicted Colors")
    plt.axis('off')
    
    plt.savefig(save_path)
    print(f"Saved visualization to {save_path}")

if __name__ == "__main__":
    # Find a test image
    raw_png_dir = project_root / "data" / "raw" / "png"
    test_images = list(raw_png_dir.glob("*.png"))
    
    if not test_images:
        print("No test images found.")
        sys.exit(1)
        
    test_image = test_images[0]
    checkpoint = project_root / "checkpoints" / "best_model.pth"
    output_dst = project_root / "data" / "samples" / "generated" / f"{test_image.stem}_generated.dst"
    
    if not checkpoint.exists():
        print(f"Checkpoint not found: {checkpoint}")
        # Try to find any checkpoint
        checkpoints = list((project_root / "checkpoints").glob("*.pth"))
        if checkpoints:
            checkpoint = checkpoints[0]
            print(f"Using alternative checkpoint: {checkpoint}")
        else:
            print("No checkpoints found. Please train the model first.")
            sys.exit(1)
            
    run_inference(str(test_image), str(checkpoint), str(output_dst))
