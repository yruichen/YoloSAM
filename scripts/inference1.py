import torch
import cv2
import numpy as np
from typing import Union, Tuple, List, Dict, Optional
from pathlib import Path
from matplotlib import pyplot as plt
from ultralytics import YOLO

from utils.config import YoloSAMInferenceConfig, YOLOConfig, SAMFinetuneConfig
from models.yolo import YOLOModel
from models.sam import SAMModel
from utils.prompt import BoxPromptGenerator
from utils.z_score_norm import PercentileNormalize


class YoloSAMInference:
    def __init__(self, config: YoloSAMInferenceConfig):
        self.device = config.device
        self.config = config

        self.yolo_model = YOLO(config.yolo_checkpoint_path)

        self.sam_config = SAMFinetuneConfig(
            sam_path=config.sam_checkpoint_path,
            model_type="vit_b",
            device=config.device
        )
        self.sam_model = SAMModel(self.sam_config)
        self.sam_model.eval()

        self.normalizer = PercentileNormalize(lower_percentile=0.1, upper_percentile=99.9)

        print(f"YoloSAM Inference pipeline initialized on {config.device}")

    def preprocess_image(self, image_path: Union[str, Path, np.ndarray]) -> Tuple[np.ndarray, torch.Tensor, np.ndarray]:
        if isinstance(image_path, (str, Path)):
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path

        original_image = image.copy()

        resized_image = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_LINEAR)

        normalized_dict = self.normalizer(image=resized_image)
        normalized_image = normalized_dict['image']

        if isinstance(normalized_image, np.ndarray):
            sam_image_tensor = torch.from_numpy(normalized_image).permute(2, 0, 1).float()
        else:
            sam_image_tensor = normalized_image.permute(2, 0, 1).float()

        sam_image_tensor = sam_image_tensor.unsqueeze(0).to(self.device)

        return original_image, sam_image_tensor, resized_image

    def detect_objects(self, image_for_yolo: np.ndarray) -> List[Dict]:
        results = self.yolo_model.predict(
            image_for_yolo,
            conf=self.config.yolo_conf_threshold,
            iou=self.config.yolo_iou_threshold,
            max_det=self.config.yolo_max_detections,
            verbose=False,
            imgsz=1024
        )

        detections = []
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'boxes') and len(result.boxes) > 0:
                for box in result.boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())

                    detections.append({
                        'bbox': xyxy,
                        'confidence': float(conf),
                        'class': cls
                    })
        return detections

    def segment_with_sam(
            self,
            sam_image_tensor: torch.Tensor,
            detections: List[Dict],
            original_image_shape: Tuple[int, int]
    ) -> List[Dict]:

        results = []
        h_orig, w_orig = original_image_shape

        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']

            padding = 10
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(1024, x2 + padding)
            y2 = min(1024, y2 + padding)

            sam_bbox = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)

            mask, iou_pred = self.sam_model.forward_one_image(
                image=sam_image_tensor,
                bounding_box=sam_bbox,
                is_train=False
            )

            mask = torch.sigmoid(mask)
            mask_binary = (mask > 0.5).float()
            mask_np = mask_binary[0, 0].cpu().numpy()

            mask_resized = cv2.resize(mask_np, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

            results.append({
                'bbox': [x1, y1, x2, y2],
                'mask': mask_resized,
                'confidence': detection['confidence'],
                'iou_prediction': float(iou_pred[0].cpu().detach().numpy())
            })

        return results

    def predict(self, image_path: Union[str, Path, np.ndarray]) -> Dict:
        original_image, sam_image_tensor, resized_image_for_yolo = self.preprocess_image(image_path)

        detections = self.detect_objects(resized_image_for_yolo)

        if not detections:
            return {
                'image': original_image,
                'detections': [],
                'message': 'No objects detected'
            }

        segmentation_results = self.segment_with_sam(
            sam_image_tensor,
            detections,
            original_image.shape[:2]
        )

        return {
            'image': original_image,
            'detections': segmentation_results,
            'message': f'Found {len(segmentation_results)} objects'
        }