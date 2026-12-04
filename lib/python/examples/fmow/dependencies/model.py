import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import DenseNet161_Weights, densenet161

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MAX_GROUPS = 32

def find_num_groups(num_channels: int, max_groups: int) -> int:
    for num_groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % num_groups == 0: 
            return num_groups
    return 1

def use_group_normalization(module: nn.Module, max_groups: int) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            num_groups = find_num_groups(num_channels, max_groups)
            setattr(module, name, nn.GroupNorm(num_groups, num_channels))
        else:
            use_group_normalization(child, max_groups)

def freeze_layers(model: nn.Module) -> None:
    # Layers used by FedSpace
    trainable_layers = ("features.denseblock4", "features.norm5", "classifier")
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(trainable_layers)


class FMoWModel(nn.Module):
    """Accept images or cached features through the same model(batch) interface."""

    def __init__(self, model: nn.Module, use_cached_features: bool = False):
        super().__init__()
        # Keep the original top-level names so existing checkpoints load directly.
        self.features = model.features
        self.classifier = model.classifier
        self.use_cached_features = use_cached_features

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Used by the cache builder to compute the frozen prefix once per image."""
        features = images
        for name, layer in self.features.named_children():
            if name == "denseblock4":
                break
            features = layer(features)
        return features

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self.use_cached_features:
            features = self.features.denseblock4(batch)
            features = self.features.norm5(features)
        else:
            features = self.features(batch)
        features = F.relu(features, inplace=True)
        features = F.adaptive_avg_pool2d(features, (1, 1))
        return self.classifier(torch.flatten(features, 1))

def build_model(num_classes: int=62, *, use_cached_features: bool = False) -> FMoWModel:
    model = densenet161(weights=DenseNet161_Weights.IMAGENET1K_V1)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)

    use_group_normalization(model, MAX_GROUPS)
    freeze_layers(model)

    return FMoWModel(model, use_cached_features=use_cached_features)
