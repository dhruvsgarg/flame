"""Shared, read-only FP32 features indexed by the original FMoW image IDs."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .model import IMAGENET_MEAN, IMAGENET_STD

CACHE_DIR = "feature_cache_fp32"


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_weight_hash(model):
    """Exclude only the established trainable suffix, not arbitrary frozen flags."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name.startswith(("features.denseblock4", "features.norm5", "classifier")):
            continue
        if parameter.requires_grad:
            raise ValueError(f"Feature cache requires a frozen prefix: {name}")
        value = parameter.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def preprocessing_identity(image_size):
    return {"image_size": image_size, "color": "RGB", "resize": "bilinear-antialias",
            "normalization_mean": IMAGENET_MEAN, "normalization_std": IMAGENET_STD,
            "dtype": "float32"}


def build_feature_cache(model, dataset, image_ids, output=None, *, metadata_path,
                        image_size=224, batch_size=16, device="cuda"):
    """Publish one complete cache; failed builds never appear at the final path.

    `dataset` must use FMoW's deterministic RGB preprocessing. IDs are the
    original metadata row IDs, including gaps occupied by validation/test rows.
    """
    output = Path(output) if output is not None else Path(metadata_path).parent / CACHE_DIR
    if output.exists():
        raise FileExistsError(output)
    ids = np.sort(np.asarray(image_ids, dtype=np.int64))
    if ids.ndim != 1 or not len(ids) or np.any(ids < 0) or np.any(np.diff(ids) <= 0):
        raise ValueError("Cache image IDs must be nonempty, nonnegative and unique")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Feature cache construction requires an FP32 model")
    manifest = {"schema": 1, "frozen_weights_sha256": frozen_weight_hash(model),
                "metadata_sha256": file_hash(metadata_path),
                "preprocessing": preprocessing_identity(image_size)}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    try:
        loader = DataLoader(Subset(dataset, ids.tolist()), batch_size=batch_size,
                            shuffle=False, num_workers=0)
        offset = 0
        for images, targets in loader:
            values = model.extract_features(images.to(device)).cpu().numpy()
            if offset == 0:
                shape = (len(ids), *values.shape[1:])
                features = np.lib.format.open_memmap(staging / "features.npy", mode="w+",
                                                    dtype=np.float32, shape=shape)
                labels = np.lib.format.open_memmap(staging / "labels.npy", mode="w+",
                                                  dtype=np.int64, shape=(len(ids),))
            end = offset + len(values)
            features[offset:end] = values
            labels[offset:end] = targets.numpy()
            offset = end
        features.flush()
        labels.flush()
        manifest["shape"] = list(features.shape)
        del features, labels
        np.save(staging / "image_ids.npy", ids)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


class _FeatureCache(Dataset):
    """Memory-map one artifact across trainers; `__getitem__` takes an image ID.

    Subsets must retain the satellite's original image IDs and capture cutoff.
    Copies are limited to the requested sample, never the full feature array.
    """

    def __init__(self, path, *, metadata_path, image_size=224):
        path = Path(path)
        self.manifest = json.loads((path / "manifest.json").read_text())
        if (self.manifest["schema"] != 1
                or self.manifest["preprocessing"] != preprocessing_identity(image_size)
                or self.manifest["metadata_sha256"] != file_hash(metadata_path)):
            raise ValueError("Feature cache metadata/preprocessing mismatch; rebuild the cache")
        self.features = np.load(path / "features.npy", mmap_mode="r")
        self.image_ids = np.load(path / "image_ids.npy", mmap_mode="r")
        self.labels = np.load(path / "labels.npy", mmap_mode="r")
        if (self.features.dtype != np.float32
                or list(self.features.shape) != self.manifest["shape"]
                or self.image_ids.dtype != np.int64 or self.labels.dtype != np.int64
                or self.image_ids.shape != (len(self.features),)
                or self.labels.shape != (len(self.features),)
                or self.image_ids.ndim != 1 or np.any(np.diff(self.image_ids) <= 0)):
            raise ValueError("Invalid feature cache array layout")

    def validate_model(self, model):
        if frozen_weight_hash(model) != self.manifest["frozen_weights_sha256"]:
            raise ValueError("Feature cache frozen weights mismatch; rebuild the cache")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, image_id):
        row = int(np.searchsorted(self.image_ids, image_id))
        if row == len(self.image_ids) or self.image_ids[row] != image_id:
            raise KeyError(f"Image {image_id} is absent from the feature cache")
        return torch.from_numpy(self.features[row].copy()), int(self.labels[row])
