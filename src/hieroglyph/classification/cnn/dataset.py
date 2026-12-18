import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class HieroglyphCropDataset(Dataset):
    def __init__(self, csv_path, labels_map_path, split, transform=None):
        self.transform = transform
        self.split = split
        
        # Load dataset splits
        df = pd.read_csv(csv_path)
        
        # Filter by split
        self.df = df[df['split'] == split].reset_index(drop=True)
        
        # For train and val splits, exclude UNKNOWN
        if split in ['train', 'val']:
            self.df = self.df[self.df['label'] != 'UNKNOWN'].reset_index(drop=True)
            
        # Load label map
        import json
        with open(labels_map_path, 'r') as f:
            self.label_map = json.load(f)
            
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        crop_id = row['crop_id']
        
        # Relative path resolving to processed folder
        rel_path = row['path']
        img_path = os.path.join("data/processed/crops", rel_path)
        
        # Load image
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        # Handle labels mapping
        label_str = row['label']
        if label_str == 'UNKNOWN' or label_str not in self.label_map:
            # Use -1 or dummy label index for unknown test targets
            label_idx = -1
        else:
            label_idx = self.label_map[label_str]
            
        return {
            'image': image,
            'label_idx': torch.tensor(label_idx, dtype=torch.long),
            'crop_id': crop_id,
            'label_str': label_str
        }
