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

    def mask_to_bboxes(self, mask: np.ndarray, min_area: int = 100) -> List[Tuple[float, float, float, float]]:
        if mask.max() > 1:
            mask = (mask > 127).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bboxes = []
        height, width = mask.shape

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)

            if w * h < min_area:
                continue

            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            width_norm = w / width
            height_norm = h / height

            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width_norm = max(0, min(1, width_norm))
            height_norm = max(0, min(1, height_norm))

            bboxes.append((x_center, y_center, width_norm, height_norm))

        return bboxes

    def convert_single_mask(self, mask_path: Path, output_path: Path, min_area: int = 100):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Warning: Could not read mask {mask_path}")
            return

        bboxes = self.mask_to_bboxes(mask, min_area)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            for bbox in bboxes:
                x_center, y_center, width, height = bbox
                f.write(f"{self.class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

    def convert_dataset_inplace(self, base_path: str, min_area: int = 50, splits: List[str] = ['train', 'val']):
        base_path = Path(base_path)
        self._generate_dataset_yaml(base_path)

        for split in splits:
            print(f"\nProcessing {split} dataset...")
            split_dir = base_path / split

            mask_dir = split_dir / 'masks'
            if not mask_dir.exists():
                mask_dir = split_dir / 'mask'
            if not mask_dir.exists():
                mask_dir = split_dir / 'manual'

            img_dir = split_dir / 'images'

            if not mask_dir.exists() or not img_dir.exists():
                print(f"Skipping {split}: Mask or images directory not found")
                continue

            label_dir = split_dir / 'labels'
            if label_dir.exists():
                shutil.rmtree(label_dir)
            label_dir.mkdir(parents=True, exist_ok=True)

            cache_path = split_dir / 'labels.cache'
            if cache_path.exists():
                os.remove(cache_path)

            img_map = {}
            valid_img_exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}

            for img_file in img_dir.iterdir():
                if img_file.suffix.lower() in valid_img_exts:
                    file_id = img_file.stem.split('_')[0]
                    img_map[file_id] = img_file.stem

            mask_files = list(mask_dir.glob('*'))
            valid_mask_files = [f for f in mask_files if
                                f.suffix.lower() in valid_img_exts or f.suffix.lower() == '.gif']

            print(f"Found {len(valid_mask_files)} mask files, matching images...")

            count = 0
            for mask_file in tqdm(valid_mask_files, desc=f"Converting {split}"):
                mask_id = mask_file.stem.split('_')[0]

                if mask_id in img_map:
                    target_filename = img_map[mask_id]
                else:
                    target_filename = mask_file.stem.replace('_manual1', '').replace('_mask', '')

                label_file = label_dir / f"{target_filename}.txt"
                self.convert_single_mask(mask_file, label_file, min_area)
                count += 1

            print(f"{split} completed: Generated {count} label files -> {label_dir}")

    def _generate_dataset_yaml(self, base_path: Path):
        yaml_content = f"""
            path: {base_path.absolute()}
            train: train/images
            val: val/images
            test:

            nc: 1
            names: ['vessel']

            train_labels: train/yolo_labels
            val_labels: val/yolo_labels

            metrics: ['precision', 'recall', 'mAP50', 'mAP50-95']
            """
        yaml_path = base_path / 'dataset.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content.strip())
        print(f"Generated dataset config file: {yaml_path}")


def main():
    converter = MaskToYOLOConverter(class_id=0)

    converter.convert_dataset_inplace(
        base_path='./sample_data',
        min_area=5,
        splits=['train', 'val']
    )


if __name__ == "__main__":
    main()