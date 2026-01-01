import sys
import os
import shutil
from pathlib import Path

# Add project root to python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data.converter import batch_convert_to_dst

def prepare_data():
    # Define paths
    samples_patterns_dir = project_root / "data" / "samples" / "patterns"
    samples_images_dir = project_root / "data" / "samples" / "images"
    
    raw_dst_dir = project_root / "data" / "raw" / "dst"
    raw_png_dir = project_root / "data" / "raw" / "png"
    
    # Create directories if they don't exist
    raw_dst_dir.mkdir(parents=True, exist_ok=True)
    raw_png_dir.mkdir(parents=True, exist_ok=True)
    
    print("Step 1: Converting PES files to DST...")
    if samples_patterns_dir.exists():
        batch_convert_to_dst(
            input_dir=samples_patterns_dir,
            output_dir=raw_dst_dir,
            recursive=False
        )
    else:
        print(f"Warning: {samples_patterns_dir} does not exist.")

    print("\nStep 2: Copying images...")
    if samples_images_dir.exists():
        count = 0
        for img_file in samples_images_dir.glob("*.png"):
            dest_file = raw_png_dir / img_file.name
            shutil.copy2(img_file, dest_file)
            print(f"Copied {img_file.name}")
            count += 1
        print(f"Copied {count} images to {raw_png_dir}")
    else:
        print(f"Warning: {samples_images_dir} does not exist.")

if __name__ == "__main__":
    prepare_data()
