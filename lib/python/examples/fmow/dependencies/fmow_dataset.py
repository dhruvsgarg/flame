from pathlib import Path
import logging

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from model import IMAGENET_MEAN, IMAGENET_STD
from fmow.dependencies.feature_cache import CACHE_DIR, _FeatureCache

logger = logging.getLogger(__name__)

class FMoWDataset(Dataset):
    def __init__(self, root_dir, transform=None, *, split=None, cache_features=True):
        self.root_dir = Path(root_dir)
        self.data = pd.read_csv(self.root_dir / "rgb_metadata.csv")
        self.transform = transform
        self.categories = sorted(self.data["category"].unique())
        self.categories_to_idx = {c: i for i, c in enumerate(self.categories)}
        # Keep original metadata row IDs for satellite capture indexing.
        self.split = split
        self.cache_features = cache_features
        self._cache = None

    def __len__(self) -> int:
        return len(self.data)


    def __getitem__(self, idx: int):
        if self._cache is not None:
            return self._cache[idx]
        row = self.data.iloc[idx]
        image = Image.open(self.root_dir / "images" / f"rgb_img_{idx}.png").convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = self.categories_to_idx[row["category"]]
        return image, label

    def get_split_indices(self, split: str) -> np.ndarray:
        return np.flatnonzero((self.data["split"] == split).to_numpy())

    def prepare_model(self, model):
        """Match the model to this dataset, validating any cached frozen prefix."""
        if self._cache is not None:
            self._cache.validate_model(model)
        model.use_cached_features = self._cache is not None

    def set_transform(self, image_size: int) -> transforms.Compose:
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ])
        cache_path = self.root_dir / CACHE_DIR
        if self.split == "train" and self.cache_features and not cache_path.exists():
            raise FileNotFoundError(f"Feature cache missing at {cache_path}; run "
                "setup/setup_fmow.py features with your FMoW config, or set dataset.cache_features: false")
        self._cache = (_FeatureCache(cache_path, metadata_path=self.root_dir / "rgb_metadata.csv",
                                    image_size=image_size)
                       if self.split == "train" and self.cache_features else None)
        logger.info("FMoW %s inputs: %s", self.split or "image",
                    f"cached features from {cache_path}" if self._cache is not None else "RGB images")
