from collections import OrderedDict

import numpy as np
import pytest
import torch
from PIL import Image
import pandas as pd

from fmow.dependencies.feature_cache import CACHE_DIR, _FeatureCache, build_feature_cache
from fmow.dependencies.fmow_dataset import FMoWDataset
from fmow.dependencies.model import FMoWModel


def tiny_model():
    model = torch.nn.Module()
    model.features = torch.nn.Sequential(OrderedDict([
        ("conv0", torch.nn.Conv2d(3, 4, 1)),
        ("denseblock4", torch.nn.Conv2d(4, 4, 1)),
        ("norm5", torch.nn.GroupNorm(2, 4)),
    ]))
    model.features.conv0.requires_grad_(False)
    model.classifier = torch.nn.Linear(4, 2)
    return FMoWModel(model)


@pytest.fixture
def cache_case(tmp_path):
    torch.manual_seed(13)
    model = tiny_model()
    (tmp_path / "images").mkdir()
    for i in range(8):
        pixels = torch.randint(0, 256, (4, 4, 3), dtype=torch.uint8).numpy()
        Image.fromarray(pixels).save(tmp_path / "images" / f"rgb_img_{i}.png")
    metadata = tmp_path / "rgb_metadata.csv"
    pd.DataFrame({"category": ["a", "b"] * 4,
                  "split": ["train" if i in (1, 4, 7) else "val" for i in range(8)]}).to_csv(
                      metadata, index=False)
    dataset = FMoWDataset(tmp_path)
    dataset.set_transform(4)
    output = tmp_path / CACHE_DIR
    manifest = build_feature_cache(model, dataset, [7, 1, 4],
        metadata_path=metadata, image_size=4, batch_size=2, device="cpu")
    return model, dataset, metadata, output, manifest


def test_real_pngs_use_original_image_ids_and_match_prefix(tmp_path):
    from PIL import Image
    import pandas as pd
    from fmow.dependencies.fmow_dataset import FMoWDataset

    (tmp_path / "images").mkdir()
    pd.DataFrame({"category": ["a", "b", "a"], "split": ["train", "val", "train"]}).to_csv(
        tmp_path / "rgb_metadata.csv", index=False)
    for i in range(3):
        Image.fromarray(np.full((7, 7, 3), i * 50, dtype=np.uint8)).save(
            tmp_path / "images" / f"rgb_img_{i}.png")
    dataset = FMoWDataset(tmp_path)
    dataset.set_transform(4)
    model = tiny_model()
    build_feature_cache(model, dataset, dataset.get_split_indices("train"), tmp_path / "cache",
        metadata_path=tmp_path / "rgb_metadata.csv", image_size=4, device="cpu")
    cache = _FeatureCache(tmp_path / "cache", metadata_path=tmp_path / "rgb_metadata.csv", image_size=4)
    for i in [0, 2]:
        feature, label = cache[i]
        torch.testing.assert_close(feature, model.extract_features(dataset[i][0][None])[0])
        assert label == dataset[i][1]
    with pytest.raises(KeyError):
        cache[1]


def test_cache_is_shared_read_only_and_validates_frozen_weights(cache_case):
    model, dataset, metadata, output, manifest = cache_case
    cache = _FeatureCache(output, metadata_path=metadata, image_size=4)
    other = _FeatureCache(output, metadata_path=metadata, image_size=4)
    assert isinstance(cache.features, np.memmap) and not cache.features.flags.writeable
    assert cache.features.filename == other.features.filename
    assert cache.image_ids.tolist() == [1, 4, 7]
    assert manifest["shape"] == [3, 4, 4, 4]
    cache.validate_model(model)
    # Updating the suffix must not invalidate reusable frozen-prefix features.
    with torch.no_grad():
        model.classifier.weight.add_(1)
    cache.validate_model(model)
    values, label = cache[7]
    torch.testing.assert_close(values, model.extract_features(dataset[7][0][None])[0])
    assert label == 1
    values.zero_()
    assert torch.count_nonzero(cache[7][0]) > 0
    with torch.no_grad():
        model.features.conv0.weight.add_(1)
    with pytest.raises(ValueError, match="frozen weights mismatch"):
        cache.validate_model(model)


def test_cache_rejects_wrong_metadata_preprocessing_and_layout(cache_case):
    _, _, metadata, output, _ = cache_case
    original = metadata.read_bytes()
    with pytest.raises(ValueError, match="metadata/preprocessing mismatch"):
        _FeatureCache(output, metadata_path=metadata, image_size=8)
    metadata.write_text("changed labels\n")
    with pytest.raises(ValueError, match="metadata/preprocessing mismatch"):
        _FeatureCache(output, metadata_path=metadata, image_size=4)
    metadata.write_bytes(original)
    np.save(output / "labels.npy", np.zeros(2, dtype=np.int64))
    with pytest.raises(ValueError, match="array layout"):
        _FeatureCache(output, metadata_path=metadata, image_size=4)


def test_failed_build_is_not_published_and_existing_cache_is_not_overwritten(tmp_path):
    metadata = tmp_path / "meta.csv"
    metadata.write_text("metadata\n")
    output = tmp_path / "cache"
    model = tiny_model()
    class BrokenDataset:
        def __getitem__(self, index):
            raise RuntimeError("decode failed")
    with pytest.raises(RuntimeError, match="decode failed"):
        build_feature_cache(model, BrokenDataset(), [1], output,
            metadata_path=metadata, image_size=4, device="cpu")
    assert not output.exists() and not list(tmp_path.glob("cache.building-*"))
    output.mkdir()
    with pytest.raises(FileExistsError):
        build_feature_cache(model, BrokenDataset(), [1], output,
            metadata_path=metadata, device="cpu")


def test_training_dataset_discovers_cache_and_configures_model(cache_case):
    model, raw, _, output, _ = cache_case
    training = FMoWDataset(raw.root_dir, split="train")
    training.set_transform(4)
    training.prepare_model(model)
    assert model.use_cached_features
    torch.testing.assert_close(training[7][0], model.extract_features(raw[7][0][None])[0])
    assert training[7][1] == raw[7][1]
    assert len(training) == len(raw)
    np.testing.assert_array_equal(training.get_split_indices("train"), [1, 4, 7])
    disabled = FMoWDataset(raw.root_dir, split="train", cache_features=False)
    disabled.set_transform(4)
    disabled.prepare_model(model)
    assert not model.use_cached_features and disabled[7][0].shape == (3, 4, 4)

    # Test/validation data and cache construction continue to use images.
    raw.prepare_model(model)
    assert not model.use_cached_features and raw[0][0].shape == (3, 4, 4)
    for split in (None, "val", "test"):
        images = FMoWDataset(raw.root_dir, split=split)
        images.set_transform(4)
        images.prepare_model(model)
        assert not model.use_cached_features and images[0][0].shape == (3, 4, 4)
    held = output.with_name("held-cache")
    output.rename(held)
    uncached = FMoWDataset(raw.root_dir, split="train")
    with pytest.raises(FileNotFoundError, match="setup_fmow.py features"):
        uncached.set_transform(4)
    uncached = FMoWDataset(raw.root_dir, split="train", cache_features=False)
    uncached.set_transform(4)
    uncached.prepare_model(model)
    assert not model.use_cached_features and uncached[7][0].shape == (3, 4, 4)


def test_automatic_cache_rejects_incompatible_preprocessing_and_weights(cache_case):
    model, raw, _, _, _ = cache_case
    training = FMoWDataset(raw.root_dir, split="train")
    with pytest.raises(ValueError, match="metadata/preprocessing mismatch"):
        training.set_transform(8)
    training.set_transform(4)
    with torch.no_grad():
        model.features.conv0.weight.add_(1)
    with pytest.raises(ValueError, match="frozen weights mismatch"):
        training.prepare_model(model)


def test_config_defaults_to_caching_and_setup_builds_then_reuses(cache_case, tmp_path, monkeypatch):
    from copy import deepcopy
    from fmow.setup.config import DatasetConfig, FMoWConfig
    import fmow.setup.build_feature_cache as setup

    model, raw, _, output, _ = cache_case
    config = FMoWConfig(dataset=DatasetConfig(root_dir=str(raw.root_dir), image_size=4, num_classes=2))
    assert config.dataset.cache_features is True
    monkeypatch.setattr(setup, "build_model", lambda n: deepcopy(model))
    # Existing artifacts are validated and kept, including their data-file mtime.
    before = (output / "features.npy").stat().st_mtime_ns
    setup.prepare_feature_cache(config, device="cpu")
    assert (output / "features.npy").stat().st_mtime_ns == before
    output.rename(tmp_path / "previous-cache")
    setup.prepare_feature_cache(config, device="cpu")
    restored = FMoWDataset(raw.root_dir, split="train")
    restored.set_transform(4)
    torch.testing.assert_close(restored[7][0], model.extract_features(raw[7][0][None])[0])
    with torch.no_grad():
        model.features.conv0.weight.add_(1)
    with pytest.raises(ValueError, match="frozen weights mismatch"):
        setup.prepare_feature_cache(config, device="cpu")


def test_disabled_cache_config_skips_setup_work(tmp_path, monkeypatch):
    from fmow.setup.config import load_config
    import fmow.setup.build_feature_cache as setup

    path = tmp_path / "fmow.yaml"
    path.write_text("dataset:\n  cache_features: false\n")
    config = load_config(path)
    assert config.dataset.cache_features is False
    monkeypatch.setattr(setup, "build_model", lambda n: pytest.fail("Disabled cache must not load a model"))
    assert setup.prepare_feature_cache(config, device="cpu") is None
