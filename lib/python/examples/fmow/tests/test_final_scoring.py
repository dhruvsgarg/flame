"""Full-test scores and final committed artifacts on both FMoW aggregators."""

import importlib
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from flame.common.util import MLFramework


@pytest.fixture(params=["main_fedavg_agg", "main_asyncfl_agg"])
def agg(request, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "aggregator/pytorch"))
    module = importlib.import_module(request.param)
    cls = (module.PyTorchFMoWAggregator if request.param == "main_fedavg_agg"
           else module.PyTorchFMoWAsyncAggregator)
    obj = cls.__new__(cls)
    obj.config = SimpleNamespace(hyperparameters=SimpleNamespace(
        eval_every_n_rounds=10, eval_every_n_commits=1,
        checkpoint={"enabled": "True", "every_n_rounds": 50}))
    obj.model = torch.nn.Linear(1, 2)
    with torch.no_grad():
        obj.model.weight.zero_()
        obj.model.bias.copy_(torch.tensor([1., 0.]))
    # The final 17 labels expose the old five-batch/80-image truncation.
    labels = torch.cat([torch.zeros(80), torch.ones(17)]).long()
    obj.test_loader = DataLoader(TensorDataset(torch.ones(97, 1), labels), batch_size=16)
    obj.device = torch.device("cpu")
    obj._round, obj._rounds, obj._round_committed = 10, 100, True
    obj.framework = MLFramework.PYTORCH
    obj.weights = {k: v.clone() for k, v in obj.model.state_dict().items()}
    obj._update_model()
    obj._work_done = False
    obj._vclock = SimpleNamespace(now=432000.)
    obj.simulated, obj.time_mode = True, "simulated"
    obj.loss_list = []
    obj._eval_emit = Mock()
    obj.registry_client = Mock()
    obj.config.job = SimpleNamespace(name="fmow", job_id="test")
    monkeypatch.setenv("FLAME_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    return obj


def test_periodic_score_includes_every_test_sample(agg):
    agg.evaluate()
    agg._wait_for_fmow_evaluation()
    round_num, loss, accuracy = agg._eval_emit.call_args.args
    assert round_num == 10
    assert accuracy == pytest.approx(80 / 97)
    assert loss == pytest.approx(.3132616875 + 17 / 97)


def test_horizon_saves_and_scores_last_commit_despite_both_cadences(agg, tmp_path):
    agg.config.hyperparameters.checkpoint = {"enabled": "False"}
    agg._round = 7
    agg._update_model()
    agg.evaluate()  # Commit 7 is outside the periodic evaluation cadence.
    assert not agg._eval_emit.called
    committed = {k: v.clone() for k, v in agg.model.state_dict().items()}
    agg._round, agg._round_committed, agg._work_done = 8, False, True
    agg._agg_goal_weights = {k: v + 100 for k, v in committed.items()}
    agg._eval_snapshot_model = Mock(return_value=None)  # Final scoring bypasses the shared stride.
    agg.evaluate()  # The incomplete cycle must not become a committed version.
    agg.save_model()
    checkpoint = torch.load(tmp_path / "checkpoints/final.pt", weights_only=True)
    assert checkpoint["round"] == 7
    assert checkpoint["sim_time_s"] == 432000
    for name, value in committed.items():
        torch.testing.assert_close(checkpoint["state_dict"][name], value)
    assert agg._eval_emit.call_args.args[0] == 7
    assert agg._eval_emit.call_args.args[2] == pytest.approx(80 / 97)
    agg._eval_snapshot_model.assert_not_called()
    agg.registry_client.save_model.assert_called_once()
    assert not list((tmp_path / "checkpoints").glob("*.tmp"))


def test_final_score_bypasses_shared_snapshot_stride(agg):
    agg.config.hyperparameters.eval_every_n_commits = 2
    agg._eval_commit_seq = 1  # The next periodic snapshot is skipped.
    agg.evaluate()
    assert not agg._eval_emit.called
    agg._round += 1  # As increment_round does after the last commit.
    agg.save_model()
    assert agg._eval_emit.call_args.args[0] == 10
    assert agg._eval_emit.call_args.args[2] == pytest.approx(80 / 97)


def test_shutdown_waits_for_periodic_score_without_scoring_it_twice(agg, tmp_path):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def emit(*args):
        started.set()
        assert release.wait(5)

    agg._eval_emit.side_effect = emit
    agg.evaluate()
    assert started.wait(5)

    def finish():
        agg.save_model()
        finished.set()

    worker = threading.Thread(target=finish)
    worker.start()
    try:
        assert not finished.wait(.05)
        assert not (tmp_path / "checkpoints/final.pt").exists()
    finally:
        release.set()
        worker.join(5)
    assert finished.is_set()
    agg._eval_emit.assert_called_once()
    assert (tmp_path / "checkpoints/final.pt").exists()


def test_final_score_failure_is_reported_after_checkpoint_is_saved(agg, tmp_path):
    agg._round = 7
    agg._update_model()
    agg.evaluate()
    agg.model.forward = Mock(side_effect=RuntimeError("test read failed"))
    with pytest.raises(RuntimeError, match="test read failed"):
        agg.save_model()
    assert (tmp_path / "checkpoints/final.pt").exists()
    agg.registry_client.save_model.assert_not_called()
