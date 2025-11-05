import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np

from models.sam import build_sam_vit_b, build_sam_vit_h
from models.sam_LoRa import LoRA_Sam
from data.cirrmri_dataset import CirrMRIDataset, collate_fn


class SAMFineTuner:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Build model
        self.model = self._build_model()
        
        # Setup data
        self.train_loader, self.val_loader = self._setup_data()
        
        # Setup optimizer
        self.optimizer, self.scheduler = self._setup_optimizer()
        
        # Loss function
        self.criterion = self._get_loss_function()
        
    def _build_model(self):
        """
        Build SAM model with LoRA fine-tuning
        """
        # Load pretrained SAM
        if self.args.model_type == 'vit_b':
            sam = build_sam_vit_b(
                args=self.args,
                checkpoint=self.args.checkpoint
            )
        elif self.args.model_type == 'vit_h':
            sam = build_sam_vit_h(
                args=self.args,
                checkpoint=self.args.checkpoint
            )
        else:
            raise ValueError(f"Unknown model type: {self.args.model_type}")
        
        # Wrap with LoRA
        model = LoRA_Sam(
            args=self.args,
            sam_model=sam,
            r=self.args.lora_rank  # LoRA rank
        )
        
        model = model.to(self.device)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters: {trainable_params:,} / {total_params:,} "
              f"({100*trainable_params/total_params:.2f}%)")
        
        return model
    
    def _setup_data(self):
        """Setup data loaders"""
        train_dataset = CirrMRIDataset(
            data_root=self.args.data_root,
            split='train',
            modality=self.args.modality,
            target_size=self.args.image_size,
            slice_range=(0.2, 0.8)  # Skip edge slices
        )
        
        val_dataset = CirrMRIDataset(
            data_root=self.args.data_root,
            split='val',
            modality=self.args.modality,
            target_size=self.args.image_size,
            slice_range=(0.2, 0.8)
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def _setup_optimizer(self):
        """Setup optimizer and scheduler"""
        # Only optimize LoRA parameters
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.args.epochs,
            eta_min=self.args.learning_rate * 0.01
        )
        
        return optimizer, scheduler
    
    def _get_loss_function(self):
        """
        Combined loss function for medical image segmentation
        """
        def combined_loss(pred_masks, gt_masks, pred_iou, gt_iou):
            """
            Args:
                pred_masks: (B, 1, H, W) predicted masks
                gt_masks: (B, H, W) ground truth masks
                pred_iou: (B, 1) predicted IoU scores
                gt_iou: (B, 1) ground truth IoU scores
            """
            # 1. Dice Loss
            dice_loss = self._dice_loss(pred_masks, gt_masks)
            
            # 2. Focal Loss (handles class imbalance)
            focal_loss = self._focal_loss(pred_masks, gt_masks)
            
            # 3. IoU Loss
            iou_loss = nn.MSELoss()(pred_iou, gt_iou)
            
            # Combined loss
            total_loss = (
                self.args.dice_weight * dice_loss +
                self.args.focal_weight * focal_loss +
                self.args.iou_weight * iou_loss
            )
            
            return total_loss, {
                'dice': dice_loss.item(),
                'focal': focal_loss.item(),
                'iou': iou_loss.item()
            }
        
        return combined_loss
    
    def _dice_loss(self, pred, target):
        """
        Dice loss for segmentation
        """
        smooth = 1.0
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred = pred.view(-1)
        target = target.view(-1).float()
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        
        return 1 - dice
    
    def _focal_loss(self, pred, target, alpha=0.25, gamma=2):
        """
        Focal loss for handling class imbalance
        """
        pred = torch.sigmoid(pred)
        target = target.float()
        
        # Binary cross entropy
        bce = nn.BCELoss(reduction='none')(pred.view(-1), target.view(-1))
        
        # Focal weight
        pt = torch.exp(-bce)
        focal_weight = alpha * (1 - pt) ** gamma
        
        focal_loss = (focal_weight * bce).mean()
        return focal_loss
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        dice_scores = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.args.epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['images'].to(self.device)  # (B, 3, 1024, 1024)
            masks = batch['masks'].to(self.device)    # (B, 1024, 1024)
            bboxes = batch['bboxes'].to(self.device)  # (B, 4)
            
            # Prepare batched input for SAM
            batched_input = []
            for i in range(images.size(0)):
                batched_input.append({
                    'image': images[i],
                    'boxes': bboxes[i].unsqueeze(0),  # (1, 4)
                    'original_size': (self.args.image_size, self.args.image_size)
                })
            
            # Forward pass
            outputs = self.model(
                batched_input,
                multimask_output=False,
                image_size=self.args.image_size
            )
            
            # Extract predictions
            pred_masks = torch.stack([out['masks'] for out in outputs])  # (B, 1, H, W)
            pred_iou = torch.stack([out['iou_predictions'] for out in outputs])  # (B, 1)
            
            # Calculate ground truth IoU
            gt_iou = self._calculate_iou(pred_masks, masks.unsqueeze(1))
            
            # Loss
            loss, loss_dict = self.criterion(pred_masks, masks, pred_iou, gt_iou)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            dice = self._calculate_dice(pred_masks, masks)
            dice_scores.append(dice)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'dice': f"{dice:.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.2e}"
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_dice = np.mean(dice_scores)
        
        return avg_loss, avg_dice
    
    def validate(self):
        """Validate on validation set"""
        self.model.eval()
        
        total_loss = 0
        dice_scores = []
        iou_scores = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                images = batch['images'].to(self.device)
                masks = batch['masks'].to(self.device)
                bboxes = batch['bboxes'].to(self.device)
                
                # Prepare input
                batched_input = []
                for i in range(images.size(0)):
                    batched_input.append({
                        'image': images[i],
                        'boxes': bboxes[i].unsqueeze(0),
                        'original_size': (self.args.image_size, self.args.image_size)
                    })
                
                # Forward
                outputs = self.model(
                    batched_input,
                    multimask_output=False,
                    image_size=self.args.image_size
                )
                
                pred_masks = torch.stack([out['masks'] for out in outputs])
                pred_iou = torch.stack([out['iou_predictions'] for out in outputs])
                
                gt_iou = self._calculate_iou(pred_masks, masks.unsqueeze(1))
                
                # Loss
                loss, _ = self.criterion(pred_masks, masks, pred_iou, gt_iou)
                total_loss += loss.item()
                
                # Metrics
                dice = self._calculate_dice(pred_masks, masks)
                iou = self._calculate_iou(pred_masks, masks.unsqueeze(1))
                
                dice_scores.append(dice)
                iou_scores.append(iou.mean().item())
        
        avg_loss = total_loss / len(self.val_loader)
        avg_dice = np.mean(dice_scores)
        avg_iou = np.mean(iou_scores)
        
        return avg_loss, avg_dice, avg_iou
    
    def _calculate_dice(self, pred, target):
        """Calculate Dice coefficient"""
        pred = (torch.sigmoid(pred) > 0.5).float()
        target = target.float()
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        
        dice = (2. * intersection) / (union + 1e-8)
        return dice.item()
    
    def _calculate_iou(self, pred, target):
        """Calculate IoU"""
        pred = (torch.sigmoid(pred) > 0.5).float()
        target = target.float()
        
        intersection = (pred * target).sum(dim=(-2, -1))
        union = pred.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1)) - intersection
        
        iou = intersection / (union + 1e-8)
        return iou
    
    def train(self):
        """Main training loop"""
        best_dice = 0.0
        
        for epoch in range(1, self.args.epochs + 1):
            # Train
            train_loss, train_dice = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_dice, val_iou = self.validate()
            
            # Scheduler step
            self.scheduler.step()
            
            # Logging
            print(f"\nEpoch {epoch}/{self.args.epochs}")
            print(f"Train - Loss: {train_loss:.4f}, Dice: {train_dice:.4f}")
            print(f"Val   - Loss: {val_loss:.4f}, Dice: {val_dice:.4f}, IoU: {val_iou:.4f}")
            
            # Save best model
            if val_dice > best_dice:
                best_dice = val_dice
                self.save_checkpoint(epoch, val_dice, 'best')
                print(f"✓ New best model saved (Dice: {val_dice:.4f})")
            
            # Save periodic checkpoint
            if epoch % self.args.save_freq == 0:
                self.save_checkpoint(epoch, val_dice, f'epoch_{epoch}')
    
    def save_checkpoint(self, epoch, dice, name):
        """Save model checkpoint"""
        save_dir = Path(self.args.save_dir) / self.args.experiment_name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'dice': dice,
            'args': self.args
        }
        
        save_path = save_dir / f'{name}.pth'
        torch.save(checkpoint, save_path)


def main():
    parser = argparse.ArgumentParser()
    
    # Data
    parser.add_argument('--data_root', type=str, required=True,
                       help='Path to CirrMRI600+ dataset')
    parser.add_argument('--modality', type=str, default='T1W', choices=['T1W', 'T2W'])
    parser.add_argument('--image_size', type=int, default=1024)
    
    # Model
    parser.add_argument('--model_type', type=str, default='vit_b', 
                       choices=['vit_b', 'vit_h'])
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to pretrained SAM checkpoint')
    parser.add_argument('--lora_rank', type=int, default=4,
                       help='LoRA rank (lower = fewer parameters)')
    
    # LoRA configuration
    parser.add_argument('--if_encoder_lora_layer', action='store_true', default=True)
    parser.add_argument('--if_decoder_lora_layer', action='store_true', default=True)
    parser.add_argument('--encoder_lora_layer', type=int, nargs='+', 
                       default=list(range(12)),
                       help='Which encoder layers to apply LoRA')
    
    # Training
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--num_workers', type=int, default=4)
    
    # Loss weights
    parser.add_argument('--dice_weight', type=float, default=0.5)
    parser.add_argument('--focal_weight', type=float, default=0.3)
    parser.add_argument('--iou_weight', type=float, default=0.2)
    
    # Saving
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--experiment_name', type=str, default='sam_cirrmri')
    parser.add_argument('--save_freq', type=int, default=10)
    
    # GPU
    parser.add_argument('--devices', type=int, nargs='+', default=[0])
    parser.add_argument('--if_split_encoder_gpus', action='store_true', default=False)
    
    args = parser.parse_args()
    
    # Train
    trainer = SAMFineTuner(args)
    trainer.train()


if __name__ == '__main__':
    main()