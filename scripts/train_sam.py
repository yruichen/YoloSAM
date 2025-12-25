import torch
from torch.utils.data import DataLoader, default_collate
from typing import Optional, Dict
import os
from tqdm import tqdm
import wandb
import numpy as np
from monai.metrics import DiceMetric
from matplotlib import pyplot as plt

from models.sam import SAMModel
from utils.loss import CombinedLoss
from utils.dataset import SAMDataset
from utils.config import SAMFinetuneConfig, SAMDatasetConfig

def sam_collate_fn(batch):
    """
    自定义的 collate_fn，用于处理可变尺寸的 prompt 数据 (如 boxes, points)。
    """
    batch = list(filter(lambda x: x is not None, batch))
    if not batch:
        return None

    collated_batch = {}
    keys = batch[0].keys()

    for key in keys:
        data_list = [d[key] for d in batch]
        if key in ['boxes', 'points_coords', 'points_labels']:
            if data_list[0] is None:
                collated_batch[key] = None
            else:
                collated_batch[key] = data_list
        else:
            collated_batch[key] = default_collate(data_list)
            
    return collated_batch

class TrainSAM:
    def __init__(
        self,
        config: SAMFinetuneConfig,
        train_dataset: SAMDataset,
        val_dataset: SAMDataset,
    ):
        self.config = config
        self.device = torch.device(config.device)
    
        self.output_dir = os.path.join('/root/autodl-tmp/runs', config.wandb_name)

        self.run_number = 0
        while os.path.exists(os.path.join(self.output_dir, f'run_{self.run_number}')):
            self.run_number += 1
        self.run_name = f'run_{self.run_number}'
        self.output_dir = os.path.join(self.output_dir, self.run_name)
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize wandb
        self.init_wandb()
        
        # Initialize model and loss
        self.model = SAMModel(config)
        self.criterion = CombinedLoss(config)
        
        # Setup data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=True,
            collate_fn=sam_collate_fn
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=True,
            collate_fn=sam_collate_fn
        )
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Setup learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_dice = 0
        
        # metrics
        self.dice_metric = DiceMetric(
            include_background=True, 
            reduction="mean"
            )
        
    def init_wandb(self):
        """Initialize Weights & Biases logging"""
        wandb.init(
            project=self.config.wandb_project,
            name=self.run_name,
            config={
                "learning_rate": self.config.learning_rate,
                "batch_size": self.config.batch_size,
                "model_type": self.config.model_type,
                "lambda_dice": 1 - self.config.lambda_bce - self.config.lambda_kl,
                "lambda_bce": self.config.lambda_bce,
                "lambda_kl": self.config.lambda_kl,
            },
            mode='disabled' if self.config.wandb_mode == 'disabled' else 'online'
        )
        
    def save_checkpoint(self, is_best: bool = False):
        """
        只保存 best_model.pth 和 last_model.pth，不生成堆积文件
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_dice': self.best_val_dice,
        }
        
        # 1. 始终保存一个 'last_model.pth'，覆盖旧的，防止意外中断无法恢复
        # 这样文件夹里只会多这一个文件，不会随 Epoch 增加
        last_path = os.path.join(self.output_dir, 'last_model.pth')
        torch.save(checkpoint, last_path)
        
        # 2. 如果是最好的模型，覆盖更新 'best_model.pth'
        if is_best:
            best_path = os.path.join(self.output_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"Saved best model checkpoint to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_dice = checkpoint['best_val_dice']
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train_epoch(self) -> float:
        self.model.train()
        self.dice_metric.reset()
        epoch_loss = 0.0
        dice_scores = []
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        for batch_idx, batch in enumerate(progress_bar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            batch_loss = 0
            batch_pred_masks = []
            
            for i, _ in enumerate(images):                
                prompt_data = {}
                if batch['points_coords'] is not None:
                    prompt_data['points'] = {
                        'coords': batch['points_coords'][i],
                        'labels': batch['points_labels'][i]
                    }
                if batch['boxes'] is not None:
                    prompt_data['boxes'] = batch['boxes'][i]

                pred_mask, _ = self.model.forward_one_image(
                    image=images[i:i+1],
                    points=prompt_data.get('points'),
                    bounding_box=prompt_data.get('boxes'),
                    is_train=True
                )
                
                merged_mask, _ = torch.max(pred_mask, dim=0, keepdim=True)
                batch_pred_masks.append(merged_mask)
                
            pred_masks = torch.cat(batch_pred_masks, dim=0)
            pred_masks = torch.sigmoid(pred_masks)
            pred_masks_binary = (pred_masks > 0.5).float()
                        
            dice = self.dice_metric(y_pred=pred_masks_binary, y=masks)
            dice_scores.append(dice.mean().item())
            
            loss = self.criterion(pred=pred_masks, target=masks)
            batch_loss = loss    
            
            self.optimizer.zero_grad()
            batch_loss.backward()
            self.optimizer.step()
            
            epoch_loss += batch_loss.item()
            progress_bar.set_postfix({'loss': batch_loss.item()})
        
        epoch_loss /= len(self.train_loader)
        epoch_dice = sum(dice_scores) / len(dice_scores)
        
        wandb.log({
            "/train/loss": epoch_loss,
            "/train/dice": epoch_dice,
            "/train/learning_rate": self.scheduler.get_last_lr()[0]
        }, step=self.current_epoch)
        
        return epoch_loss, epoch_dice
    
    def validate(self) -> float:
        self.model.eval()
        self.dice_metric.reset()
        val_loss = 0.0
        dice_scores = []
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                images = batch['image'].to(self.device)
                masks = batch['mask'].float().to(self.device)
                batch_size = batch['image'].shape[0]
                
                batch_loss = 0
                batch_pred_masks = []
                
                for i in range(batch_size):
                    prompt_data = {}
                    if batch['points_coords'] is not None:
                        prompt_data['points'] = {
                            'coords': batch['points_coords'][i],
                            'labels': batch['points_labels'][i]
                        }
                    if batch['boxes'] is not None:
                        prompt_data['boxes'] = batch['boxes'][i]
                        
                    pred_mask, _ = self.model.forward_one_image(
                        image=images[i:i+1],
                        points=prompt_data.get('points'),
                        bounding_box=prompt_data.get('boxes'),
                        is_train=False
                        )
    
                    merged_mask, _ = torch.max(pred_mask, dim=0, keepdim=True)
                    batch_pred_masks.append(merged_mask)
                    
                pred_masks = torch.cat(batch_pred_masks, dim=0)
                pred_masks = torch.sigmoid(pred_masks)
                pred_masks_binary = (pred_masks > 0.5).float()
                
                dice = self.dice_metric(y_pred=pred_masks_binary, y=masks)
                dice_scores.append(dice.mean().item())
                
                loss = self.criterion(pred=pred_masks, target=masks)
                batch_loss = loss
            
                val_loss += batch_loss.item()
        
        val_loss /= len(self.val_loader)
        epoch_dice = sum(dice_scores) / len(dice_scores)
        
        wandb.log({
            "/val/loss": val_loss,
            "/val/dice": epoch_dice,
        }, step=self.current_epoch)
        
        return val_loss, epoch_dice
    
    def train(self, num_epochs: int):
        print(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_dice = self.train_epoch()
            print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Train Dice = {train_dice:.4f}")
            
            # Validate
            val_loss, val_dice = self.validate()
            print(f"Epoch {epoch}: Validation Loss = {val_loss:.4f}, Validation Dice = {val_dice:.4f}")
            
            # Update Scheduler
            self.scheduler.step()
            
            # Check for best
            is_best = val_dice > self.best_val_dice
            if is_best:
                self.best_val_dice = val_dice
            
            # 调用 Save Checkpoint
            # 逻辑修改：每个 epoch 都会调用，但 save_checkpoint 内部只会更新 last 和 best
            self.save_checkpoint(is_best)
        
        wandb.finish()
        print(f"Training completed. Best validation dice: {self.best_val_dice:.4f}")