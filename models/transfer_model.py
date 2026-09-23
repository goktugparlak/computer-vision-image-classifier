import torch.nn as nn
from torchvision import models


def create_resnet18(num_classes: int = 10, freeze_backbone: bool = True):
    """Create a pretrained ResNet18 and replace its final layer for CIFAR-10."""

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model
