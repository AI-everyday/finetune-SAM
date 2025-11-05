import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import nibabel as nib
import pandas as pd

from models.sam import build_sam_vit_b
from models.sam_LoRa import LoRA_Sam
from data.cirrmri_dataset import CirrMRIDataset, collate_fn


class SAMEvaluator:
    def __init__(self, checkpoint_path, args):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model(checkpoint_path, args)
        self.model.eval()
        
        # Load test data
        self.test_loader = self._load_test_data(args)
    
    def _load_model(self, checkpoint_path, args):
        """Load fine-tuned model"""
        # Build model
        sam = build_sam_vit_b(args=args, checkpoint=None)
        model = LoRA_Sam(args=args, sam_model=sam, r=args.lora_rank)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model.to(self.device)
    
    def _load_test_data(self, args):
        """Load test dataset"""
        test_dataset = CirrMRIDataset(
            data_root=args.data_root,
            split='test',
            modality=args.modality,
            target_size=args.image_size
        )
        
        return DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_fn
        )
    
    def evaluate(self):
        """Evaluate on test set"""
        results = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Evaluating"):
                # Get data
                images = batch['images'].to(self.device)
                masks = batch['masks'].to(self.device)
                bboxes = batch['bboxes'].to(self.device)
                case_id = batch['case_ids'][0]
                slice_idx = batch['slice_indices'][0]
                
                # Prepare input
                batched_input = [{
                    'image': images[0],
                    'boxes': bboxes[0].unsqueeze(0),
                    'original_size': (1024, 1024)
                }]
                
                # Predict
                outputs = self.model(batched_input, multimask_output=False, image_size=1024)
                pred_mask = outputs[0]['masks'][0]  # (1, H, W)
                
                # Calculate metrics
                dice = self._calculate_dice(pred_mask, masks[0])
                iou = self._calculate_iou(pred_mask, masks[0])
                hd95 = self._calculate_hd95(pred_mask, masks[0])
                
                results.append({
                    'case_id': case_id,
                    'slice_idx': slice_idx,
                    'dice': dice,
                    'iou': iou,
                    'hd95': hd95
                })
        
        # Aggregate results
        df = pd.DataFrame(results)
        
        print("\n=== Test Results ===")
        print(f"Mean Dice: {df['dice'].mean():.4f} ± {df['dice'].std():.4f}")
        print(f"Mean IoU:  {df['iou'].mean():.4f} ± {df['iou'].std():.4f}")
        print(f"Mean HD95: {df['hd95'].mean():.4f} ± {df['hd95'].std():.4f}")
        
        # Save results
        df.to_csv('test_results.csv', index=False)
        
        return df
    
    def _calculate_dice(self, pred, target):
        pred = (torch.sigmoid(pred) > 0.5).float()
        target = target.float()
        
        intersection = (pred * target).sum()
        dice = (2. * intersection) / (pred.sum() + target.sum() + 1e-8)
        return dice.item()
    
    def _calculate_iou(self, pred, target):
        pred = (torch.sigmoid(pred) > 0.5).float()
        target = target.float()
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        iou = intersection / (union + 1e-8)
        return iou.item()
    
    def _calculate_hd95(self, pred, target):
        """Calculate 95th percentile Hausdorff Distance"""
        from scipy.spatial.distance import directed_hausdorff
        
        pred = (torch.sigmoid(pred) > 0.5).cpu().numpy().squeeze()
        target = target.cpu().numpy().squeeze()
        
        # Get boundary points
        pred_points = np.argwhere(pred)
        target_points = np.argwhere(target)
        
        if len(pred_points) == 0 or len(target_points) == 0:
            return float('inf')
        
        # Calculate Hausdorff distance
        d1 = directed_hausdorff(pred_points, target_points)[0]
        d2 = directed_hausdorff(target_points, pred_points)[0]
        
        return max(d1, d2)