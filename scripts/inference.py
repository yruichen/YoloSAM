import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict
import matplotlib.pyplot as plt
from PIL import Image

from models.yolo import YOLOModel
from models.sam import SAMModel
from utils.config import YOLOConfig, SAMFinetuneConfig, YoloSAMInferenceConfig
from utils.prompt import BoxPromptGenerator


class YoloSAMInference:
    def __init__(
        self,
        config: YoloSAMInferenceConfig
    ):
        self.device = config.device
        
        # Initialize YOLO model
        self.yolo_config = YOLOConfig(
            checkpoint_path=config.yolo_checkpoint_path,
            device=config.device,
            conf_threshold=config.yolo_conf_threshold,
            iou_threshold=config.yolo_iou_threshold,
            max_detections=config.yolo_max_detections,
            dataset_path=None,
            val_dataset_path=None
        )
        self.yolo_model = YOLOModel(self.yolo_config)
        
        # Initialize SAM model
        self.sam_config = SAMFinetuneConfig(
            sam_path=config.sam_checkpoint_path,
            checkpoint_path=None, # Change to config.sam_checkpoint_path for training
            model_type="vit_b",
            device=config.device
        )
        self.sam_model = SAMModel(self.sam_config)
        
        # Initialize prompt generator
        self.box_prompt_generator = BoxPromptGenerator(
            enable_direction_aug=False,
            enable_size_aug=False
        )
        
        print(f"YoloSAM Inference pipeline initialized on {config.device}")
    
    def preprocess_image(self, image_path: Union[str, Path, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess image for inference."""
        if isinstance(image_path, (str, Path)):
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path
        
        # Store original image
        original_image = image.copy()
        
        # Resize for SAM (1024x1024)
        sam_image = cv2.resize(image, (1024, 1024))
        sam_image_tensor = torch.from_numpy(sam_image).permute(2, 0, 1).float() / 255.0
        sam_image_tensor = sam_image_tensor.unsqueeze(0)  # Add batch dimension
        
        return original_image, sam_image_tensor
    
    def detect_objects(self, image_path: Union[str, Path, np.ndarray]) -> List[Dict]:
        """Detect objects using YOLO model."""
        results = self.yolo_model.predict(image_path, verbose=False)
        
        detections = []
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'boxes') and len(result.boxes) > 0:
                for box in result.boxes:
                    # Get box coordinates in xyxy format
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': xyxy,  # [x1, y1, x2, y2]
                        'confidence': float(conf),
                        'class': cls,
                        'class_name': self.yolo_config.class_names[cls] if cls < len(self.yolo_config.class_names) else f'class_{cls}'
                    })
        
        return detections
    
    def segment_with_sam(
        self, 
        sam_image_tensor: torch.Tensor, 
        detections: List[Dict],
        original_image_shape: Tuple[int, int]
    ) -> List[Dict]:
        """Segment detected objects using SAM model."""
        results = []
        
        for detection in detections:
            bbox = detection['bbox']
            
            # Convert bbox to SAM image coordinates (1024x1024)
            h_orig, w_orig = original_image_shape[:2]
            x1, y1, x2, y2 = bbox
            
            # Scale coordinates to SAM image size (1024x1024)
            x1_sam = int(x1 * 1024 / w_orig)
            y1_sam = int(y1 * 1024 / h_orig)
            x2_sam = int(x2 * 1024 / w_orig)
            y2_sam = int(y2 * 1024 / h_orig)
            
            # Create bounding box tensor for SAM
            sam_bbox = torch.tensor([x1_sam, y1_sam, x2_sam, y2_sam], dtype=torch.float32)
            
            # Get segmentation mask from SAM
            mask, iou_pred = self.sam_model.forward_one_image(
                image=sam_image_tensor,
                bounding_box=sam_bbox,
                is_train=False
            )
            
            # Process mask
            mask = torch.sigmoid(mask)
            mask_binary = (mask > 0.5).float()
            mask_np = mask_binary[0, 0].cpu().numpy()  # Remove batch and channel dims
            
            # Scale mask back to original image size
            mask_resized = cv2.resize(mask_np, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
            
            results.append({
                'bbox': bbox,
                'mask': mask_resized,
                'confidence': detection['confidence'],
                'class': detection['class'],
                'class_name': detection['class_name'],
                'iou_prediction': float(iou_pred[0].cpu().detach().numpy())
            })
        
        return results
    
    def predict(self, image_path: Union[str, Path, np.ndarray]) -> Dict:
        """Complete inference pipeline: YOLO detection + SAM segmentation."""
        # Preprocess image
        original_image, sam_image_tensor = self.preprocess_image(image_path)
        
        # Detect objects with YOLO
        detections = self.detect_objects(image_path)
        
        if not detections:
            return {
                'image': original_image,
                'detections': [],
                'message': 'No objects detected by YOLO'
            }
        
        # Segment objects with SAM
        segmentation_results = self.segment_with_sam(
            sam_image_tensor, 
            detections, 
            original_image.shape
        )
        
        return {
            'image': original_image,
            'detections': segmentation_results,
            'message': f'Detected and segmented {len(segmentation_results)} objects'
        }
    
    def visualize_results(
        self, 
        results: Dict, 
        save_path: Optional[str] = None,
        show_confidence: bool = True  # 保留以兼容旧调用，但实际上不使用
    ) -> np.ndarray:
        """
        生成包含三个子图的可视化结果：原图、合并Mask、最终叠加图。

        Args:
            results (Dict): 包含 'image' 和 'detections' 键的字典。
            save_path (Optional[str], optional): 保存结果的路径。默认为 None。
            show_confidence (bool, optional): 是否显示置信度。默认为 True (但实际上不使用).

        Returns:
            np.ndarray: 包含三个子图的 RGB 图像。
        """
        # 1. 提取数据
        original_image = results['image'].copy()
        detections = results['detections']
        
        # 定义亮绿色
        vessel_color_rgb = (0, 255, 0)
        
        # 2. 创建一个空白画布，用于合并所有掩码
        combined_mask = np.zeros(original_image.shape[:2], dtype=np.uint8)

        # 3. 循环处理每个检测结果，将掩码叠加到画布上
        for detection in detections:
            mask = detection['mask']
            combined_mask[mask > 0.5] = 255  # 将掩码区域设为白色，方便可视化

        # 4. 将合并的掩码转换为 RGB 格式，用于后续叠加
        combined_mask_rgb = np.stack([combined_mask] * 3, axis=-1)

        # 5. 将合并的掩码以半透明形式叠加到原始图像上
        # 先将合并的掩码转换为亮绿色
        colored_mask_overlay = np.zeros_like(original_image, dtype=np.uint8)
        colored_mask_overlay[combined_mask > 0] = vessel_color_rgb

        # 使用 cv2.addWeighted 进行图像混合
        final_result = cv2.addWeighted(original_image, 0.3, colored_mask_overlay, 0.7, 0)

        # 6. 创建包含三个子图的图像
        fig, axes = plt.subplots(1, 3, figsize=(24, 8))  # 1行3列
        
        # --- 子图 1: 原始图像 ---
        axes[0].imshow(original_image)
        axes[0].set_title('Origin', fontsize=14)
        axes[0].axis('off')

        # --- 子图 2: 合并的掩码 ---
        axes[1].imshow(combined_mask, cmap='gray')  # 使用灰度图显示
        axes[1].set_title('Mask', fontsize=14)
        axes[1].axis('off')

        # --- 子图 3: 最终结果 ---
        axes[2].imshow(final_result)
        axes[2].set_title('Combine', fontsize=14)
        axes[2].axis('off')

        plt.tight_layout()

        # 将 Matplotlib 图转换为 NumPy 数组
        fig.canvas.draw()
        img_np = np.array(fig.canvas.renderer.buffer_rgba())
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2RGB) # 移除alpha通道

        # 7. 保存结果 (如果提供了路径)
        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
            print(f"可视化结果保存到: {save_path}")

        # 关闭 Matplotlib 图，释放内存
        plt.close(fig)

        return img_np
    
 
def main():
    """Example usage of the YoloSAM inference pipeline."""
    
    # Configuration
    config = YoloSAMInferenceConfig(
        yolo_checkpoint_path="runs/yolo_scar_detection2/weights/best.pt",
        sam_checkpoint_path="checkpoints/sam_vit_b_01ec64.pth",
        device="cpu"
    )
    
    # Initialize inference pipeline
    inference_pipeline = YoloSAMInference(
        config=config
    )
    
    # Single image inference
    image_path = "sample_data/val/images/Case_P004_slice_02.png"
    
    if Path(image_path).exists():
        print(f"Running inference on: {image_path}")
        
        # Predict
        results = inference_pipeline.predict(image_path)
        
        # Print results
        print(f"Results: {results['message']}")
        for i, detection in enumerate(results['detections']):
            print(f"Detection {i+1}:")
            print(f"  Class: {detection['class_name']}")
            print(f"  Confidence: {detection['confidence']:.3f}")
            print(f"  IoU Prediction: {detection['iou_prediction']:.3f}")
            print(f"  Bbox: {detection['bbox']}")
        
        # Visualize and save results
        output_image = inference_pipeline.visualize_results(
            results, 
            save_path="inference_result.jpg"
        )
        
        # Display using matplotlib
        plt.figure(figsize=(12, 8))
        plt.imshow(output_image)
        plt.title("YoloSAM Inference Results")
        plt.axis('off')
        plt.show()
    
    else:
        print(f"Image not found: {image_path}")
        print("Please update the image_path in the main function")



if __name__ == "__main__":
    main()