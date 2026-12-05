from copy import deepcopy

import numpy as np
import pytest
import torch

from flame.config import TrainerAvailState
from test_cached_training import trainer_for_dataset
from test_feature_cache import cache_case
from fmow.dependencies.fmow_dataset import FMoWDataset


@pytest.mark.parametrize("use_cache", [False, True])
def test_eval_refreshes_captures_resets_utility_and_preserves_weights(cache_case, tmp_path, monkeypatch, use_cache):
    model, dataset, metadata, output, _ = cache_case
    if use_cache:
        dataset = FMoWDataset(dataset.root_dir, split="train")
        dataset.set_transform(4)
    trainer = trainer_for_dataset(tmp_path, monkeypatch, model, dataset)
    trainer.task_to_perform = "eval"
    trainer.client_notify = {"trace": "satellite"}
    trainer._refresh_avl_state = lambda: None
    trainer.avl_state = TrainerAvailState.AVL_TRAIN
    trainer.training_delay_enabled, trainer.training_delay_s = True, 20.
    trainer._sim_send_ts = 10
    before = deepcopy(trainer.model.state_dict())
    trainer._stat_utility = 100000.
    grad_modes = []
    trainer.model.features.denseblock4.register_forward_hook(
        lambda *args: grad_modes.append(torch.is_grad_enabled()))
    torch.manual_seed(42)
    trainer.evaluate()
    first_utility = trainer._stat_utility
    assert trainer.dataset_size == 3 and list(trainer.image_buffer) == [1, 4, 7]
    assert 0 < first_utility < 100000
    assert trainer._sim_completion_ts >= 11
    assert not any(grad_modes)
    assert not trainer.model.training
    assert all(p.grad is None for p in trainer.model.parameters())
    for name, value in before.items():
        torch.testing.assert_close(trainer.model.state_dict()[name], value)
    torch.manual_seed(42)
    trainer.evaluate()
    assert trainer._stat_utility == pytest.approx(first_utility)


def test_cached_and_image_eval_report_the_same_utility(cache_case, tmp_path, monkeypatch):
    model, dataset, metadata, output, _ = cache_case
    cache = FMoWDataset(dataset.root_dir, split="train")
    cache.set_transform(4)
    utilities = []
    for data in (dataset, cache):
        trainer = trainer_for_dataset(tmp_path, monkeypatch, model, data)
        trainer.task_to_perform, trainer.client_notify = "eval", {"trace": "satellite"}
        trainer._refresh_avl_state = lambda: None
        trainer.avl_state = TrainerAvailState.AVL_TRAIN
        trainer.training_delay_enabled, trainer.training_delay_s = False, 0.
        trainer._sim_send_ts = 10
        torch.manual_seed(42)
        trainer.evaluate()
        utilities.append(trainer._stat_utility)
    assert utilities[1] == pytest.approx(utilities[0], rel=1e-5)


@pytest.mark.parametrize("delivered", [False, True])
def test_empty_or_undelivered_eval_does_not_reuse_previous_task_state(cache_case, tmp_path, monkeypatch, delivered):
    model, dataset, _, _, _ = cache_case
    trainer = trainer_for_dataset(tmp_path, monkeypatch, model, dataset)
    trainer.task_to_perform, trainer.client_notify = "eval", {"trace": "satellite"}
    trainer.capture_events = np.array([[20, 1]])
    trainer._sim_send_ts = 10
    trainer.satellite_assignment_delivered = lambda: delivered
    trainer._stat_utility, trainer.dataset_size = 99., 10
    trainer._sim_completion_ts = 999.
    trainer.evaluate()
    assert trainer._stat_utility == trainer.dataset_size == 0
    assert trainer._sim_round_duration == 0 and trainer._sim_completion_ts == 10
