import sys
import os
from pathlib import Path
from tqdm import tqdm

# Add project root to python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data.dst_parser import DSTParser
from src.data.label_extractor import LabelExtractor

def extract_labels():
    # Define paths
    raw_dst_dir = project_root / "data" / "raw" / "dst"
    labels_dir = project_root / "data" / "processed" / "labels"
    
    # Create output directory
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize tools
    parser = DSTParser()
    extractor = LabelExtractor(image_size=512)
    
    # Get list of DST files
    dst_files = list(raw_dst_dir.glob("*.dst"))
    
    if not dst_files:
        print(f"No DST files found in {raw_dst_dir}")
        return
    
    print(f"Found {len(dst_files)} DST files. Extracting labels...")
    
    success_count = 0
    error_count = 0
    
    for dst_file in tqdm(dst_files):
        try:
            # 1. Parse DST file
            sequence = parser.parse(str(dst_file))
            
            # 2. Extract labels
            labels = extractor.extract(sequence)
            
            # 3. Save labels
            labels.save(str(labels_dir))
            
            success_count += 1
            
        except Exception as e:
            print(f"Error processing {dst_file.name}: {str(e)}")
            error_count += 1
            
    print(f"\nExtraction complete.")
    print(f"Successfully processed: {success_count}")
    print(f"Errors: {error_count}")
    print(f"Labels saved to: {labels_dir}")

if __name__ == "__main__":
    extract_labels()
