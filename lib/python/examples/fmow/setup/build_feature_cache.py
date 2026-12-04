"""Build shared FP32 features once, before launching FMoW trainers."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_FMOW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_FMOW.parent))
sys.path.insert(0, str(_FMOW / "dependencies"))

from fmow.dependencies.feature_cache import CACHE_DIR, _FeatureCache, build_feature_cache
from fmow.dependencies.fmow_dataset import FMoWDataset
from fmow.dependencies.model import build_model
from fmow.setup.config import load_config


def prepare_feature_cache(config, *, batch_size=16, checkpoint=None, device="cuda"):
    """Build missing features or validate/reuse them, respecting the FMoW config."""
    if not config.dataset.cache_features:
        print("Feature cache disabled in config; using RGB images.")
        return None
    started = time.monotonic()
    dataset = FMoWDataset(config.dataset.root_dir)
    dataset.set_transform(config.dataset.image_size)
    model = build_model(config.dataset.num_classes).to(device).eval()
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("state_dict", state))
    path = dataset.root_dir / CACHE_DIR
    reused = path.exists()
    if reused:
        cache = _FeatureCache(path, metadata_path=dataset.root_dir / "rgb_metadata.csv",
                              image_size=config.dataset.image_size)
        cache.validate_model(model)
        manifest = cache.manifest
    else:
        manifest = build_feature_cache(model, dataset, dataset.get_split_indices("train"),
            metadata_path=dataset.root_dir / "rgb_metadata.csv",
            image_size=config.dataset.image_size, batch_size=batch_size, device=device)
    print(json.dumps({"cache": str(path.resolve()), "reused": reused,
                      "build_wall_s": time.monotonic() - started, **manifest}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(_FMOW / "configs/fmow_config.yaml"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--checkpoint", help="Optional state_dict whose frozen prefix will be cached")
    args = parser.parse_args()
    prepare_feature_cache(load_config(args.config), batch_size=args.batch_size, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
