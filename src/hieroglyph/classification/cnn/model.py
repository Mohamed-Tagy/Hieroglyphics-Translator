import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights

def get_resnet50_model(num_classes=817, pretrained=True):
    if pretrained:
        weights = ResNet50_Weights.DEFAULT
    else:
        weights = None
    
    model = models.resnet50(weights=weights)
    
    # Modify the fully connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    return model
