import cv2
import numpy as np
from pathlib import Path
import os
from typing import List, Tuple, Optional
from tqdm import tqdm
import shutil


class MaskToYOLOConverter:
    """Convert mask images to YOLO format labels."""

    def __init__(self, class_id: int = 0):
        self.class_id = class_id

    def mask_to_bboxes(self, mask: np.ndarray, min_area: int = 20) -> List[Tuple[float, float, float, float]]:
        # Binarization and noise reduction: Clean small noise first to avoid invalid boxes
        if mask.max() > 1:
            mask = (mask > 127).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)

        # Morphological closing: Connect vessel breakpoints and reduce fragmented boxes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        bboxes = []
        height, width = mask.shape

        # Optimized grid strategy: Vessels are slender, use 4x4 grid to avoid over-segmentation
        grid_rows = 4
        grid_cols = 4
        step_h = height // grid_rows
        step_w = width // grid_cols

        for r in range(grid_rows):
            for c in range(grid_cols):
                y_start = r * step_h
                x_start = c * step_w
                y_end = (r + 1) * step_h if r < grid_rows - 1 else height
                x_end = (c + 1) * step_w if c < grid_cols - 1 else width

                patch = mask[y_start:y_end, x_start:x_end]
                if patch.sum() == 0:
                    continue

                # Find contours with more details preserved (adapt to slender vessels)
                contours, _ = cv2.findContours(patch, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

                for contour in contours:
                    lx, ly, lw, lh = cv2.boundingRect(contour)
                    if lw * lh < min_area:
                        continue

                    # Coordinate restoration and normalization (keep 6 decimals for higher precision)
                    global_x = x_start + lx
                    global_y = y_start + ly
                    x_center = (global_x + lw / 2) / width
                    y_center = (global_y + lh / 2) / height
                    width_norm = lw / width
                    height_norm = lh / height

                    # Filter extremely narrow/tall abnormal boxes to avoid annotation noise
                    if width_norm < 0.005 or height_norm < 0.005:
                        continue

                    bboxes.append((x_center, y_center, width_norm, height_norm))

        return bboxes

    def convert_single_mask(self, mask_path: Path, output_path: Path, min_area: int = 100):
        """Convert a single mask file to YOLO label format."""
        # Read mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Warning: Could not read mask {mask_path}")
            return

        # Get bounding boxes
        bboxes = self.mask_to_bboxes(mask, min_area)

        # Write YOLO labels
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            for bbox in bboxes:
                x_center, y_center, width, height = bbox
                f.write(f"{self.class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

    def convert_dataset_inplace(self, base_path: str, min_area: int = 50, splits: List[str] = ['train', 'val']):
        base_path = Path(base_path)

        # 1. Auto-generate dataset yaml file
        self._generate_dataset_yaml(base_path, splits)

        for split in splits:
            print(f"\nProcessing {split} dataset...")
            split_dir = base_path / split

            # Compatibility check for mask directory paths
            mask_dir = next((split_dir / d for d in ['masks', 'mask', 'manual'] if (split_dir / d).exists()), None)
            img_dir = split_dir / 'images'

            if not mask_dir or not img_dir:
                print(f"Skipping {split}: Mask or images directory not found")
                continue

            label_dir = split_dir / 'labels'
            if label_dir.exists():
                shutil.rmtree(label_dir)
            label_dir.mkdir(parents=True, exist_ok=True)

            # Clean old cache file
            if (split_dir / 'labels.cache').exists():
                os.remove(split_dir / 'labels.cache')

            # ========== Fixed matching logic ==========
            valid_img_exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
            img_files = [f for f in img_dir.iterdir() if f.suffix.lower() in valid_img_exts]
            mask_files = list(mask_dir.glob('*'))

            print(f"Found {len(img_files)} images, matching corresponding masks...")

            count = 0
            for img_file in tqdm(img_files, desc=f"Converting {split}"):
                # Core logic: Image_01L.jpg -> stem is Image_01L
                img_stem = img_file.stem

                # Find mask file starting with the image stem in mask folder
                # This can match masks like Image_01L_1stHO.png
                target_mask = None
                for m in mask_files:
                    if m.stem.startswith(img_stem):
                        target_mask = m
                        break

                if target_mask:
                    label_file = label_dir / f"{img_stem}.txt"
                    # Call the original mask_to_bboxes logic
                    self.convert_single_mask(target_mask, label_file, min_area)
                    count += 1
                else:
                    print(f"  Mask not found for {img_file.name}")

            print(f"{split} completed: Generated {count} label files -> {label_dir}")

    def _generate_dataset_yaml(self, base_path: Path, splits: List[str]):
        """Auto-generate dataset.yaml compatible with current path structure"""
        # Dynamically get train and validation split folder names
        train_split = splits[0]
        val_split = splits[1] if len(splits) > 1 else splits[0]

        yaml_content = f"""
            path: {base_path.absolute()}
            train: {train_split}/images
            val: {val_split}/images
            test:

            nc: 1
            names: ['vessel']
            """
        yaml_path = base_path / 'dataset.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content.strip())
        print(f"Generated dataset config file: {yaml_path}")


def main():
    """Convert masks to YOLO labels in the same folder structure."""
    converter = MaskToYOLOConverter(class_id=0)  # 0 for 'vessel' class (adjust if needed)

    # Convert your dataset in place
    converter.convert_dataset_inplace(
        base_path='./sample_data',
        min_area=5,  # Minimum area threshold (adjust as needed)
        splits=['train', 'val']
    )


if __name__ == "__main__":
    main()