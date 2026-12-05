from pathlib import Path

import pytest
import torch
from sortedcontainers import SortedDict

from flame.config import SelectorType
from flame.mode.message import MessageType as M
from flame.optimizer.fedbuff import FedBuff
from flame.selector.async_oort import AsyncOortSelector
from flame.selector.properties import PROP_STAT_UTILITY
from test_async_delivery import AsyncChannel, Link, runtime


class FelixChannel(AsyncChannel):
    selector_sort = SelectorType.ASYNC_OORT

    def __init__(self, durations, goal, concurrency=None, capture_at=0):
        super().__init__(durations, goal, concurrency, capture_at)
        self._selector = AsyncOortSelector(c=concurrency or len(durations), aggGoal=goal,
            is_async=True, evalGoalFactor=1., evalStaleGate=1, roundNudgeType="last_train",
            selectType="default", _seed=0)

    def send_payload(self, end, msg):
        if msg[M.TASK_TO_PERFORM] == "train":
            super().send_payload(end, msg)
            self.pending[-1][1][M.STAT_UTILITY] = 5.
            return
        self.messages.append((end, msg))
        header = msg[M.SATELLITE_ASSIGNMENTS][end]
        duration = self.durations[end] / 20
        result = {M.MODEL_VERSION: msg[M.MODEL_VERSION], M.TASK_TO_PERFORM: "eval",
            M.STAT_UTILITY: 123., M.MODELED_DELAY_S: duration,
            M.SIM_COMPLETION_TS: header["model_arrival_s"] + duration,
            M.SATELLITE_ASSIGNMENT: dict(header)}
        self.pending.append((end, result))
        self.sent.append(end)


def felix_runtime(tmp_path, monkeypatch, **kwargs):
    agg, ch = runtime(tmp_path, monkeypatch, {f"t{i}": float(i + 1) for i in range(6)},
                      goal=2, concurrency=2, channel_cls=FelixChannel, **kwargs)
    agg.optimizer = FedBuff(learning_rate=1.,
        agg_rate_conf={"type": "new", "scale": .4, "a_exp": .25, "b_exp": .1})
    agg._n_updates = 0
    return agg, ch


@pytest.mark.parametrize("provider", [None, Link()])
def test_felix_completes_train_and_eval_with_empty_capture_retries(tmp_path, monkeypatch, provider):
    agg, ch = felix_runtime(tmp_path, monkeypatch, capture_at=20, provider=provider)
    eval_refreshes = 0
    commits = 0
    for _ in range(300):
        agg._distribute_weights("tag", "train")
        agg._distribute_weights("tag", "eval")
        n_updates, goal_count = agg._n_updates, agg._agg_goal_cnt
        before = agg.model.classifier.weight.detach().clone()
        agg._aggregate_weights("tag")
        if agg._agg_goal_cnt == goal_count:
            assert agg._n_updates == n_updates
            torch.testing.assert_close(agg.model.classifier.weight, before)
            if any(ch.get_end_property(e, PROP_STAT_UTILITY) == 123. for e in ch._ends):
                eval_refreshes += 1
        if agg._agg_goal_cnt == agg._agg_goal:
            commits += 1
            assert agg.model.features.weight.item() == 7.
            agg.increment_round()
            agg._reset_agg_goal_variables()
        if agg._work_done:
            break
    assert commits == 6 and agg._n_updates == 12
    assert eval_refreshes > 0
    assert {msg[M.TASK_TO_PERFORM] for _, msg in ch.messages} == {"train", "eval"}
    assert agg.fl_type == "async, felix"


def test_felix_selection_uses_current_satellite_notifications(tmp_path, monkeypatch):
    agg, ch = felix_runtime(tmp_path, monkeypatch, trace=True)
    agg.avail_knowledge, agg.avail_select_filter = "notify", True
    agg.proactive_inflight_evict = True
    agg.trainer_event_dict = {e: SortedDict({0.: "UN_AVL", 10.: "AVL_TRAIN"}) for e in ch._ends}
    agg._distribute_weights("tag")
    assert not ch.messages
    agg._aggregate_weights("tag")
    assert agg._vclock.now == 10
    agg._distribute_weights("tag")
    assert ch.messages


def test_felix_smoke_resolves_existing_async_stack_and_fmow_overrides():
    from flame.launch.baselines import load_baselines
    from flame.launch.experiment_config import load_experiment_config
    from flame.launch.runner import ExperimentRunner

    fmow = Path(__file__).parents[1]
    exp = load_experiment_config(fmow / "exports/fmow_felix_smoke_n10.yaml").experiments[0]
    baseline = load_baselines(fmow.parent / "_metadata")[exp.baseline]
    runner = ExperimentRunner.__new__(ExperimentRunner)
    cfg, _ = runner._build_aggregator_config(exp, fmow / exp.aggregator.config_template, baseline)
    main = runner._resolve_aggregator_main(exp, baseline)
    runner._validate_stack(fmow / main, cfg)
    runner._validate_selector_label(exp, cfg)
    trainer, _ = runner._build_trainer_baseline_overrides(exp, baseline)
    assert main == "aggregator/pytorch/main_asyncfl_agg.py"
    assert cfg["selector"]["sort"] == "async_oort"
    assert cfg["optimizer"]["sort"] == "fedbuff"
    assert cfg["optimizer"]["kwargs"]["agg_rate_conf"]["type"] == "new"
    assert cfg["optimizer"]["kwargs"]["dataset_name"] == "fmow"
    assert cfg["optimizer"]["kwargs"]["learning_rate"] == 1.
    assert cfg["hyperparameters"]["avail_knowledge"] == "notify"
    assert trainer["hyperparameters"]["client_notify"] == {"enabled": "True", "trace": "satellite"}
