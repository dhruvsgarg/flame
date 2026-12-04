from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fmow.dependencies.fmow_dataset import FMoWDataset
from test_feature_cache import cache_case
from test_model_delivery import make_trainer


def trainer_for_dataset(tmp_path, monkeypatch, model, dataset):
    (tmp_path / "fmow.yaml").write_text("{}")
    trainer, _ = make_trainer(tmp_path, monkeypatch, {})
    trainer.model = deepcopy(model)
    trainer.fmow_dataset = dataset
    dataset.prepare_model(trainer.model)
    trainer.capture_events = np.array([[0, 1], [0, 4], [10, 7]])
    trainer.batch_size, trainer.epochs = 2, 1
    trainer.loss_fn, trainer.use_oort_loss_fn = torch.nn.CrossEntropyLoss, "True"
    trainer.device = torch.device("cpu")
    trainer.memory_profiler = SimpleNamespace(log_component_memory=lambda *a: None)
    trainer.init_oort_variables()
    return trainer


def test_cached_and_image_sgd_match_across_capture_cutoffs(cache_case, tmp_path, monkeypatch):
    model, dataset, metadata, output, _ = cache_case
    cache = FMoWDataset(dataset.root_dir, split="train")
    cache.set_transform(4)
    image = trainer_for_dataset(tmp_path, monkeypatch, model, dataset)
    cached = trainer_for_dataset(tmp_path, monkeypatch, model, cache)
    frozen = model.features.conv0.weight.detach().clone()

    for cutoff, expected_ids in [(0, [1, 4]), (10, [1, 4, 7])]:
        for trainer in (image, cached):
            trainer._sim_send_ts = cutoff
            trainer._admit_captured_images()
            trainer._rebuild_train_loader()
            assert trainer.train_loader.dataset.indices == expected_ids
            assert list(trainer.image_buffer) == expected_ids
            trainer.reset_stat_utility()
            trainer.reset_local_accuracy()
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=.0004)
            torch.manual_seed(11 + cutoff)
            trainer._train_epoch(1)
            trainer.finalize_local_accuracy()
        assert cached._stat_utility == pytest.approx(image._stat_utility, rel=1e-5)
        assert cached._local_accuracy == image._local_accuracy
        for name, value in image.model.state_dict().items():
            torch.testing.assert_close(cached.model.state_dict()[name], value)
        torch.testing.assert_close(cached.model.features.conv0.weight, frozen)


def test_new_assignment_rejects_changed_frozen_weights(cache_case, tmp_path, monkeypatch):
    model, dataset, metadata, output, _ = cache_case
    cache = FMoWDataset(dataset.root_dir, split="train")
    cache.set_transform(4)
    trainer = trainer_for_dataset(tmp_path, monkeypatch, model, cache)
    trainer._on_training_assignment({})
    with torch.no_grad():
        trainer.model.features.conv0.weight.add_(1)
    with pytest.raises(ValueError, match="frozen weights mismatch"):
        trainer._on_training_assignment({})


@pytest.mark.parametrize("cache_present", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_load_data_selects_dataset_and_model_automatically(cache_case, tmp_path, monkeypatch, cache_present, cache_enabled):
    model, dataset, _, output, _ = cache_case
    if not cache_present:
        output.rename(output.with_name("held-cache"))
    trainer = trainer_for_dataset(tmp_path, monkeypatch, model, dataset)
    trainer.fmow_cfg.dataset.root_dir = str(dataset.root_dir)
    trainer.fmow_cfg.dataset.image_size = 4
    trainer.fmow_cfg.dataset.cache_features = cache_enabled
    trainer.fmow_cfg.satellites.leo_dir = str(tmp_path)
    np.savez(tmp_path / "captures.npz", events=[[0, 1], [10, 7]], offsets=[0, 2])
    trainer.memory_profiler.get_dataloader_memory = lambda loader: {
        "dataset_size": len(loader.dataset), "batch_size": loader.batch_size,
        "num_workers": loader.num_workers}
    if cache_enabled and not cache_present:
        with pytest.raises(FileNotFoundError, match="setup_fmow.py features"):
            trainer.load_data()
        return
    trainer.load_data()
    assert isinstance(trainer.fmow_dataset, FMoWDataset)
    assert trainer.model.use_cached_features == cache_enabled
    assert trainer.train_loader.dataset.indices == [1]
    data, _ = next(iter(trainer.train_loader))
    assert data.shape[1] == (4 if cache_enabled else 3)
    assert trainer.model(data).shape == (1, 2)


def test_cached_smoke_configures_both_roles_consistently():
    from flame.launch.baselines import load_baselines
    from flame.launch.experiment_config import load_experiment_config
    from flame.launch.runner import ExperimentRunner

    fmow = Path(__file__).parents[1]
    exp = load_experiment_config(fmow / "exports/fmow_fedavg_cached_smoke_n10.yaml").experiments[0]
    baseline = load_baselines(fmow.parent / "_metadata")[exp.baseline]
    runner = ExperimentRunner.__new__(ExperimentRunner)
    config, _ = runner._build_aggregator_config(exp, fmow / exp.aggregator.config_template, baseline)
    runner._validate_stack(fmow / runner._resolve_aggregator_main(exp, baseline), config)
    runner._validate_selector_label(exp, config)
    assert config["hyperparameters"]["fmow_config_path"] == exp.trainer.hyperparameters["fmow_config_path"]
    assert config["hyperparameters"]["fmow_config_path"].endswith("configs/fmow_config.yaml")
