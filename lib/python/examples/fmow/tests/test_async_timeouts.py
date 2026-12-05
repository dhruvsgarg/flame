"""FMoW async tasks use workload deadlines before constructing selectors."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from flame.channel_manager import _build_selector_kwargs
from flame.config import Hyperparameters, SelectorType
from flame.selector.async_oort import AsyncOortSelector
from flame.selector.fedbuff import FedBuffSelector


@pytest.fixture(params=[SelectorType.ASYNC_OORT, SelectorType.FEDBUFF])
def make_agg(request, monkeypatch):
    fmow = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(fmow / "aggregator/pytorch"))
    cls = importlib.import_module("main_asyncfl_agg").PyTorchFMoWAsyncAggregator

    def build(selector_kwargs=None, **hp):
        config = SimpleNamespace(
            selector=SimpleNamespace(sort=request.param, kwargs=selector_kwargs or {}),
            hyperparameters=Hyperparameters(rounds=1, epochs=1,
                fmow_config_path=str(fmow / "configs/fmow_config.yaml"), **hp))
        return cls(config)

    return build


def selector_for(agg):
    selector = (AsyncOortSelector if agg.config.selector.sort == SelectorType.ASYNC_OORT
                else FedBuffSelector)
    kwargs = {"c": 20, "aggGoal": 10, "is_async": True,
              "evalGoalFactor": 1., "roundNudgeType": "last_train", "selectType": "default"}
    kwargs.update(agg.config.selector.kwargs)
    return selector(**_build_selector_kwargs(agg.config.hyperparameters, kwargs))


def test_long_task_keeps_its_slot_until_the_fmow_deadline(make_agg):
    agg = make_agg()
    selector = selector_for(agg)
    assert selector.send_timeout_wait_s == agg._task_timeout_s() == 21600
    assert agg._sim_recv_timeout_s(["busy"]) == 21600
    selector.all_selected = {"busy": 0.}
    selector._reclaimed_now = set()
    selected = {"busy"}
    selector._sim_now_s = 1800.  # A legitimate task well past the old 90s timeout.
    selector._reclaim_timed_out_ends(selected)
    assert selected == {"busy"}
    selector._sim_now_s = 21601.
    selector._reclaim_timed_out_ends(selected)
    assert not selected
    assert selector.timed_out_at["busy"] == 21601.


def test_explicit_task_and_host_limits_are_preserved(make_agg):
    agg = make_agg(send_timeout_wait_s=1200, trainer_recv_wall_timeout_s=1800)
    assert agg._task_timeout_s() == selector_for(agg).send_timeout_wait_s == 1200
    assert agg._sim_recv_timeout_s(["busy"]) == 1800


def test_selector_timeout_override_also_reaches_the_barrier(make_agg):
    agg = make_agg(selector_kwargs={"send_timeout_wait_s": 900})
    assert agg._task_timeout_s() == selector_for(agg).send_timeout_wait_s == 900
