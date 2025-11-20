import torch
import torch.nn as nn
from torchvision import models

class SegmentationEncoder(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Load a pre-trained DeepLabV3+ model
        self.model = models.segmentation.deeplabv3_resnet101(
            pretrained=True, 
            progress=False
        )
        # Replace the classifier head with our number of classes
        self.model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    
    def forward(self, x):
        # The output is a dict, we take the 'out' key
        output = self.model(x)['out']
        return output