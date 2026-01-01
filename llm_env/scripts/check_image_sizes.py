from PIL import Image
from pathlib import Path

project_root = Path(__file__).parent.parent
image_dir = project_root / "data" / "raw" / "png"

for img_path in image_dir.glob("*.png"):
    with Image.open(img_path) as img:
        print(f"{img_path.name}: {img.size}")
