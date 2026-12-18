import torch
import torch.nn as nn
import pandas as pd
import json

def get_weighted_cross_entropy_loss(csv_path, labels_map_path, max_weight=50.0):
    # Load labels mapping
    with open(labels_map_path, 'r') as f:
        labels_map = json.load(f)
    num_classes = len(labels_map)
    
    # Read splits and count frequencies in train split excluding UNKNOWN
    df = pd.read_csv(csv_path)
    train_df = df[(df['split'] == 'train') & (df['label'] != 'UNKNOWN')]
    
    counts = train_df['label'].value_counts().to_dict()
    
    # Compute weights
    weights = torch.ones(num_classes, dtype=torch.float)
    for label, idx in labels_map.items():
        cnt = counts.get(label, 0)
        if cnt > 0:
            weights[idx] = 1.0 / cnt
        else:
            # If a class is not present in the training set, give it a baseline weight
            weights[idx] = 1.0
            
    # Normalize weights so that mean weight is 1.0
    mean_weight = weights.mean()
    if mean_weight > 0:
        weights = weights / mean_weight
        
    # Clip weight values to avoid numerical instability on extremely rare classes
    weights = torch.clamp(weights, max=max_weight)
    
    return nn.CrossEntropyLoss(weight=weights)
