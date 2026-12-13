# Copyright 2022 Cisco Systems, Inc. and its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License"); you
# may not use this file except in compliance with the License. You may
# obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""horizontal FL top level aggregator."""

import logging
import math
import os
import threading
import time
from copy import deepcopy
from datetime import datetime, timedelta
from typing import Optional
import numpy as np

from diskcache import Cache
from flame.availability.client_availability import ClientAvailability
from flame.channel_manager import ChannelManager
from flame.common.constants import DeviceType
from flame.common.custom_abcmeta import ABCMeta, abstract_attribute
from flame.common.util import (
    MLFramework,
    get_ml_framework_in_use,
    materialize_weights,
    model_device,
    pack_weights,
    valid_frameworks,
    weights_to_device,
    weights_to_model_device,
)
from flame.channel import VAL_CH_STATE_RECV, VAL_CH_STATE_SEND, wait_arrival
from flame.config import Config
from flame.datasamplers import datasampler_provider
from flame.mode.composer import Composer
from flame.mode.message import MessageType
from flame.mode.horizontal.nonfinite import hp_of as nonfinite_hp, nonfinite_reason, reject as nonfinite_reject
from flame.mode.horizontal.client_duration import real_client_task_train_duration
from flame.mode.role import Role
from flame.mode.tasklet import Loop, Tasklet
from flame.optimizer.train_result import TrainResult
from flame.optimizers import optimizer_provider
from flame.plugin import PluginManager, PluginType
from flame.registries import registry_provider
from flame.monitor.runtime import timer_decorator, FwdLLMStage
from flame.selector.properties import (
    PROP_LOCAL_ACCURACY,
    PROP_CLIENT_TASK_TRAIN_DURATION,
    PROP_ROUND_END_TIME,
    PROP_ROUND_START_TIME,
    PROP_SATELLITE_INDEX,
    PROP_STAT_UTILITY,
)
from flame import telemetry
from flame.telemetry.events import (
    EVENT_RUN_END,
    EVENT_TRACE_ORIGIN,
    build_agg_eval,
    build_agg_round,
    build_dispatch,
    build_utility_belief,
)
from flame.sim import VirtualClock, SimReorderBuffer
from flame.telemetry.agg_timing import agg_timing
from flame.selector.properties import PROP_SIM_SEND_TS, PROP_SIM_COMPLETION_TS

logger = logging.getLogger(__name__)


class MemCache(dict):
    """In-memory drop-in for the diskcache API the aggregators/optimizers use
    (iterkeys/pop/reset). Avoids per-commit 2 MB disk I/O; optimizers pop entries
    after consuming them, so memory stays bounded."""

    def iterkeys(self):
        return iter(list(self.keys()))

    def reset(self, *args, **kwargs):
        return None


TAG_DISTRIBUTE = "distribute"
TAG_AGGREGATE = "aggregate"

# Simulated-mode receive bounds (sync): how long to keep draining selected ends
# before committing, and the per-probe wait. In simulated mode trainers do not
# sleep, so available responders land in a tiny physical window; we collect them
# and commit the first_k with the smallest sim_completion_ts (the k that would
# finish first in real mode), independent of physical arrival jitter.
# Real MQTT delivery overhead (agg→trainer + trainer→agg) expected in both real
# and sim (localhost). Added to budget_s before firing [TIMING_OVERRUN_AGG].
_NETWORK_SLACK_S = 2.0

# Gate slack: don't hold a commit for an in-flight trainer expected to
# complete only marginally earlier than the buffered minimum (absorbs
# budget-estimate noise). Shared by `_sim_gate_is_safe` below and asyncfl's/
# fwdllm's `earlier_stuck` gates; keep this the single source of truth.
_SIM_ORDER_SLACK_S = 2.0

# Startup join barrier: how long to wait for the trainer cohort to join before
# the first selection (see _await_min_trainers). Bounded so a crashed/slow
# trainer can't deadlock startup.
MIN_TRAINERS_JOIN_TIMEOUT_S = 180


class TopAggregator(ClientAvailability, Role, metaclass=ABCMeta):
    """Top level Aggregator implements an ML aggregation role."""

    # Wedged eval thread degrades to a skip rather than stalling training.
    _EVAL_WAIT_TIMEOUT_S = 300.0

    @abstract_attribute
    def config(self) -> Config:
        """Abstract attribute for config object."""

    @abstract_attribute
    def model(self):
        """Abstract attribute for model object."""

    @abstract_attribute
    def dataset(self):
        """
        Abstract attribute for datset.

        dataset's type is Dataset (in flame/dataset.py).
        """

    def internal_init(self) -> None:
        """Initialize internal state for role."""
        # Optional deterministic seeding. Seeds process-global np.random/random/
        # torch (model init etc). The selector does NOT draw from these -- it has
        # its own dedicated `_rng`/`_pyrng` (flame/selector/__init__.py), seeded
        # separately by ChannelManager.join threading this same seed into the
        # selector's `_seed` kwarg. seed=None (default) leaves both paths unseeded.
        _seed = getattr(self.config.hyperparameters, "seed", None)
        if _seed is not None:
            import random as _random

            _seed = int(_seed)
            np.random.seed(_seed)
            _random.seed(_seed)
            try:
                import torch as _torch

                _torch.manual_seed(_seed)
                if _torch.cuda.is_available():
                    _torch.cuda.manual_seed_all(_seed)
            except Exception:
                pass
            logger.info(f"[SEED] aggregator seeded RNGs with seed={_seed}")

        # global variable for plugin manager
        self.plugin_manager = PluginManager()
        logger.info("Intializing Channel Manager in Top Aggregator for SYNC")
        self.cm = ChannelManager()
        self.cm(self.config)
        self.cm.join_all()

        self.registry_client = registry_provider.get(self.config.registry.sort)
        # initialize registry client
        self.registry_client(self.config)

        base_model = self.config.base_model
        if base_model and base_model.name != "" and base_model.version > 0:
            self.model = self.registry_client.load_model(
                base_model.name, base_model.version
            )

        self.registry_client.setup_run()
        self.metrics = dict()

        # disk cache is used for saving memory in case model is large
        # automatic eviction of disk cache is disabled with cull_limit
        # 0
        self.cache = MemCache()  # in-memory; optimizers pop after consuming

        self.optimizer = optimizer_provider.get(
            self.config.optimizer.sort, **self.config.optimizer.kwargs
        )

        self.datasampler = datasampler_provider.get(
            self.config.datasampler.sort, **self.config.datasampler.kwargs
        ).aggregator_data_sampler

        self._round = 1
        self._rounds = 1
        self._rounds = self.config.hyperparameters.rounds
        self._work_done = False

        # Target-accuracy stopping: count consecutive evals at/above the target
        # test accuracy; stop once we reach `stable_evals_above_target`. Reset on
        # any dip. `rounds`/`max_experiment_runtime_s` remain the safety cap.
        self._target_accuracy = getattr(
            self.config.hyperparameters, "target_accuracy", None
        )
        self._stable_evals_above_target = (
            getattr(self.config.hyperparameters, "stable_evals_above_target", 20)
            or 20
        )
        self._consecutive_above_target = 0
        self._target_window = getattr(self.config.hyperparameters, "target_window", None)
        self._target_evals = []

        # Simulation time mode (replaces speedup_factor). "simulated": order
        # updates by a virtual clock fed by trainer-reported completion times;
        # "real": order by physical arrival (legacy/authentic baseline).
        self.time_mode = getattr(
            self.config.hyperparameters, "time_mode", "simulated"
        )
        self.simulated = self.time_mode == "simulated"
        self._vclock = VirtualClock()
        # Per-commit overhead charged on the virtual clock (sim mode). Models the
        # MQTT/dispatch latency real mode pays per committed update that the
        # max(gpu, D) timing model omits. Default 0.0 → identical to prior runs.
        self._sim_commit_overhead_s = float(
            getattr(self.config.hyperparameters, "sim_commit_overhead_s", 0.0) or 0.0
        )
        self._sim_dispatch_latency_s = float(
            getattr(self.config.hyperparameters, "sim_dispatch_latency_s", 0.0) or 0.0
        )

        self.framework = get_ml_framework_in_use()
        if self.framework == MLFramework.UNKNOWN:
            raise NotImplementedError(
                "supported ml framework not found; "
                f"supported frameworks are: {valid_frameworks}"
            )

        self._trainers_used_in_curr_round = []
        self.agg_start_time_ts = time.time()

        # Initialize availability substrate (ClientAvailability). Sets
        # trainer_event_dict=None when sim_unavailability=False → no-op on
        # all current runs; gate-on enables the oracular trace-read path.
        self._init_availability(self.config)
        self._claim_inflight_release(self.cm._channels.values())

        # E.1: shared sim reorder buffer for withheld-update re-injection
        # (mirrors asyncfl's _sim_buffer; stays empty when gate is off).
        self._sim_buffer = SimReorderBuffer()
        self._sim_committed: set = set()
        # FX-N57: sync baselines discard stale updates (Oort-style); True reverts to accepting them.
        self._sync_accept_stale = str(getattr(self.config.hyperparameters, "sync_accept_stale", False)).lower() == "true"

        # Shared per-trainer delay cache (end -> MODELED_DELAY_S). No
        # cross-trainer fallback -- an unseen end has no entry.
        self._sim_known_delay_s: dict = {}

        self._updates_recevied = {}

        self._agg_training_stats = {}
        self._round_update_stat_keys = [
            "staleness",
            "stat_utility",
            "trainer_speed",
            "update_visibility_lag_s",
        ]
        self._round_update_values = {key: [] for key in self._round_update_stat_keys}
        # TODO Add "wt_contrib_stats" as a key later but cannot
        # directly populate it here since it is only in the optimizer.
        # For now, do it in post-proc script.

        # Configurable ground-station <-> satellite RF link budget (see
        # flame.link), symmetric to the trainer-side wiring. Disabled by
        # default; enable via hyperparameters.linkLayer.enabled. Telemetry
        # only -- computed on the SAME LinkRuntime.result_for(satellite_index,
        # timestep) call the trainer side uses (linkLayer.computeMode picks
        # "precompute" vs "per_round" identically), just from the ground
        # station's two directions instead of one:
        #   link_runtime_uplink   -- aggregator dispatching the model down to
        #     a satellite is the uplink leg (ground -> satellite).
        #   link_runtime_downlink -- a trainer's weight update arriving here
        #     is the downlink leg (satellite -> ground); recomputing it here
        #     (rather than trusting the trainer's own report) is a second,
        #     independent measurement of the same pass.
        # satellite_index for each end is unknown until that end's first
        # uplink message (MessageType.SATELLITE_INDEX) arrives -- see
        # _aggregate_weights, which caches it via PROP_SATELLITE_INDEX.
        self.link_runtime_uplink = None
        self.link_runtime_downlink = None
        link_layer = getattr(self.config.hyperparameters, "link_layer", None)
        if link_layer and link_layer.get("enabled", False):
            # Imported lazily so disabled runs never load flame.link (itur/astropy).
            try:
                from flame.link.runtime import LinkRuntime

                self.link_runtime_uplink = LinkRuntime.from_link_layer_dict(
                    link_layer, direction="uplink"
                )
            except Exception as e:
                logger.warning(
                    f"Aggregator: link layer enabled but failed to initialize "
                    f"({e}); link budget will be skipped this run."
                )
        if self.link_runtime_uplink is not None:
            self.link_runtime_downlink = LinkRuntime(
                self.link_runtime_uplink.cfg,
                self.link_runtime_uplink.ecef_km,
                direction="downlink",
            )

    def _link_timestep_now(self) -> int:
        """Aggregator's own "now", as a timestep index into the satellite
        position file -- mirrors the trainer's `_sim_now()` /
        `timestep = min(int(elapsed_s), N - 1)` pattern (see
        examples/*/trainer/pytorch/main.py's train())."""
        elapsed_s = (
            self._vclock.now if self.simulated else time.time() - self.agg_start_time_ts
        )
        return max(int(elapsed_s), 0)

    def _link_invisible_ends(self, channel) -> set:
        """Ends whose satellite is not visible to the ground station now, when
        linkLayer.routing == "direct" and linkLayer.direct.visibleOnly is set.
        Empty set otherwise. A satellite index comes from the end's first reply
        when known, else from the trainer registry (task_id -> trainer_id - 1), so
        the filter applies from the first selection. Ends with neither stay eligible."""
        rt = getattr(self, "link_runtime_uplink", None)
        if rt is None or rt.cfg.routing != "direct" or not rt.cfg.direct.visible_only:
            return set()
        from flame.link.visibility import (
            invisible_ends,
            registry_satellite_map,
            visibility_matrix,
        )

        if getattr(self, "_link_registry_sat", None) is None:
            self._link_registry_sat = registry_satellite_map(rt.cfg.trainer_registry_path)
        if getattr(self, "_link_visible", None) is None:  # geometry only; computed once
            self._link_visible = visibility_matrix(rt.ecef_km, rt.cfg)

        def sat_index_of(end):
            idx = channel.get_end_property(end, PROP_SATELLITE_INDEX)
            return idx if idx is not None else self._link_registry_sat.get(end)

        ts = self._link_timestep_now()
        hidden = invisible_ends(self._link_visible, channel._ends.keys(), sat_index_of, ts)
        unmapped = sum(1 for e in channel._ends if sat_index_of(e) is None)
        if hidden or unmapped:
            logger.info(
                f"[LINK_VISIBLE_ONLY] {len(hidden)}/{len(channel._ends)} ends not visible at t={ts}s "
                f"({unmapped} with unknown satellite)"
            )
        return hidden

    def _link_extra(self, channel, end: str, runtime) -> Optional[dict]:
        """link_* telemetry fields for `end` via `runtime` (one of
        self.link_runtime_uplink/downlink), or None if the link layer is
        disabled or `end`'s satellite_index isn't cached yet (before its
        first uplink message -- see _aggregate_weights)."""
        if runtime is None:
            return None
        sat_idx = channel.get_end_property(end, PROP_SATELLITE_INDEX)
        if sat_idx is None:
            return None
        r = runtime.result_for(int(sat_idx), self._link_timestep_now())
        return {
            "link_satellite_index": int(sat_idx),
            "link_elevation_deg": r.elevation_deg,
            "link_slant_range_km": r.slant_range_km,
            "link_visible": r.visible,
            "link_fspl_db": r.fspl_db,
            "link_atmospheric_loss_db": r.atmospheric_loss_db,
            "link_ionospheric_loss_db": r.ionospheric_loss_db,
            "link_sinr_degradation_db": r.sinr_degradation_db,
            "link_throughput_mbps": r.throughput_mbps,
            "link_throughput_loss_pct": r.throughput_loss_pct,
        }

    @property
    def version_key(self) -> tuple[int, int]:
        """(model_version, iteration): the aggregator's current step identity,
        shared by staleness checks and the selector no-repeat guard. Plain
        sync FL has no intra-round iteration axis, so iteration is always 0;
        fwdllm_aggregator overrides this for its variance-gated cadence."""
        return (self._round, 0)

    def _record_task_dispatch(self, end, task) -> None:
        """FX-D9 ledger: a re-dispatch at the same version counts as a retry."""
        ledger = getattr(self, "_task_ledger", None)
        if ledger is None:
            ledger = self._task_ledger = {}
        prev = ledger.get((end, task))
        retries = prev[2] + 1 if prev is not None and prev[0] == self._round else 0
        ledger[(end, task)] = [self._round, self._avail_now(), retries]
        if getattr(self, "_last_task_sent", None) is None:
            self._last_task_sent = {}
        self._last_task_sent[end] = task  # FX-N38: an eval reply never frees a newer train
        if not getattr(self, "simulated", False) and telemetry.is_enabled():  # C7: EV17 reads real dispatches
            ev, f = build_dispatch(round_num=self._round, end_id=end, task=task, time_mode="real")
            telemetry.emit(ev, **f)

    def _task_version_keys(self, channel, task) -> dict:
        """FX-D9: ends already tasked at this model version, for the selector's no-repeat guard. A
        train at v also blocks eval at v (same utility again); eval at v does not block train. A
        timeout-reclaimed end is released per task_retry_policy; nothing else is."""
        hp = getattr(getattr(self, "config", None), "hyperparameters", None)
        policy = str(getattr(hp, "task_retry_policy", None) or "none").lower()
        if policy not in ("none", "fixed", "exponential"):
            raise ValueError(f"task_retry_policy={policy!r}: expected none|fixed|exponential")
        base = float(getattr(hp, "task_retry_backoff_s", None) or 0.0)
        timed_out = self._timed_out_at(channel)
        now = self._avail_now()
        keys = {}
        for (end, t), (ver, disp_ts, retries) in getattr(self, "_task_ledger", {}).items():
            if ver != self._round or (t != task and not (task == "eval" and t == "train")):
                continue
            to = timed_out.get(end)
            if policy != "none" and to is not None and to >= disp_ts:
                wait = base * (2 ** retries if policy == "exponential" else 1)
                if now - to >= wait:
                    continue  # retry allowed
            keys[end] = self.version_key
        if self._sync_wait_k_on():  # FX-N37: a late update accepted at v also blocks a re-pick at v
            keys.update({e: self.version_key for e in self._sync_accepted_ends()})
        return keys

    @property
    def vclock_now(self) -> float | None:
        """Virtual-clock reading, sim mode only -- `None` in real mode.

        Real mode has no virtual clock (wall-clock IS the clock), so this
        stays `None` rather than aliasing wall-clock, which would make any
        vclock-vs-wall-clock comparison vacuous. Centralizes the
        `self.simulated` check so callers don't repeat it.
        """
        return self._vclock.now if self.simulated else None

    def _compute_aggregator_stats(self) -> None:
        for key in self._round_update_stat_keys:
            raw_values = self._round_update_values.get(key, [])
            if raw_values is None:
                self._agg_training_stats[key] = {
                    "min": None,
                    "max": None,
                    "p25": None,
                    "p50": None,
                    "p75": None,
                }
                continue

            # Filter out None values
            values = [v for v in raw_values if v is not None]

            if not values:
                self._agg_training_stats[key] = {
                    "min": None,
                    "max": None,
                    "p25": None,
                    "p50": None,
                    "p75": None,
                }
                continue

            arr = np.array(values, dtype=float)
            self._agg_training_stats[key] = {
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "p25": float(np.percentile(arr, 25)),
                "p50": float(np.percentile(arr, 50)),
                "p75": float(np.percentile(arr, 75)),
            }

    def _reset_aggregator_stats(self) -> None:
        self._per_round_update_list = []
        for key in self._round_update_stat_keys:
            self._round_update_values[key] = []

    def get(self, tag: str) -> None:
        """Get data from remote role(s)."""
        logger.debug(f"Invoking get() with tag {tag}")
        if tag == TAG_AGGREGATE:
            logger.debug(
                f"In get(), got message for tag {tag},"
                f"invoking _aggregate_weights({tag})"
            )
            self._aggregate_weights(tag)

    _sim_dispatch_latency_s = 0.0

    def _sim_send_stamp(self) -> float | None:
        """Sim send stamp: vclock + the profiled dispatch latency real pays after a commit (FX-D23)."""
        now = getattr(self, "vclock_now", None)
        if now is None or not getattr(self, "simulated", False):
            return now
        return now + self._sim_dispatch_latency_s

    def _advance_sim_clock(self, sct: float) -> None:
        """Advance vclock to a commit's sim_completion_ts + per-commit overhead."""
        before = self._vclock.now
        self._vclock.advance(sct)
        from_sct = self._vclock.now - before  # advance contributed by the sct jump
        overhead = getattr(self, "_sim_commit_overhead_s", 0.0)
        if overhead > 0.0:
            self._vclock.advance(self._vclock.now + overhead)
        # Drift diagnostics: split the vclock advance into its sct-frontier
        # vs per-commit-overhead components. If commit_gap grows monotonically,
        # overhead_cum (which the sct timeline never gets) is the prime suspect.
        self._sim_overhead_cum = getattr(self, "_sim_overhead_cum", 0.0) + max(0.0, overhead)
        self._sim_sct_adv_cum = getattr(self, "_sim_sct_adv_cum", 0.0) + max(0.0, from_sct)

    # Replaces the old reactive-EMA grace ceiling with exact per-trainer
    # knowledge; `_note_sim_known_delay` writes it, `_sim_recv_timeout_s` reads it.
    _SIM_RECV_MARGIN_S = 0.5

    # When `_sim_gate_is_safe` proves the buffered minimum is committable from
    # in-memory state alone, this pass only needs to catch what's already
    # queued -- not wait the full per-trainer delay bound. Non-zero (not 0)
    # because recv_fifo's real-mode timeout races an asyncio future across
    # threads and can spuriously time out at exactly 0; one scheduling window
    # is enough, and stays orders of magnitude below the waits it replaces.
    _SIM_GATE_FAST_PROBE_TIMEOUT_S = 0.01

    def _note_sim_known_delay(self, end, msg) -> None:
        """Cache `end`'s MODELED_DELAY_S on first observation (constant per
        trainer_id, so no decay/EMA needed). None (delays disabled) is left
        uncached, distinct from "not yet observed"."""
        if not isinstance(msg, dict):
            return
        delay = msg.get(MessageType.MODELED_DELAY_S)
        if delay is not None:
            self._sim_known_delay_s[end] = float(delay)

    def _sim_recv_timeout_s(self, ends) -> float:
        """Real-wall-clock recv_fifo timeout for `ends`. None (genuinely
        block) if any end hasn't reported MODELED_DELAY_S yet; otherwise the
        max known delay + margin -- a safe real-time bound since compute is
        fidelity-guaranteed << the modeled delay. No fallback for unseen ends."""
        cache = self._sim_known_delay_s
        if not ends or any(e not in cache for e in ends):
            return None
        return max(cache[e] for e in ends) + self._SIM_RECV_MARGIN_S

    def _sim_barrier_recv(self, channel, ends):
        """One pass bounded by known delays, then up to the task timeout for picks owing a reply (FX-D138)."""
        answered = self.__dict__.setdefault("_sim_answered_sst", {})  # end -> dispatch stamp its last reply answered (L4)
        gave_up = self.__dict__.setdefault("_sim_barrier_gave_up", set())

        def _take(md):
            answered[md[0]] = channel.get_end_property(md[0], PROP_SIM_SEND_TS)
            gave_up.discard(md[0])

        for msg, md in channel.recv_fifo(ends, first_k=len(ends), timeout=self._sim_recv_timeout_s(ends)):
            if not msg:
                break
            _take(md)
            yield msg, md
        if getattr(self, "require_complete_sim_cohort", False):
            return  # the caller reports missing replies after the independent host deadline
        hp = getattr(getattr(self, "config", None), "hyperparameters", None)
        if str(getattr(hp, "sim_barrier_awaits_picks", True)).lower() != "true":
            return

        def _owed():
            return [e for e in ends if channel.has(e) and channel.get_end_property(e, PROP_SIM_SEND_TS) is not None
                    and answered.get(e) != channel.get_end_property(e, PROP_SIM_SEND_TS)]

        owed = _owed()
        if not owed:
            return
        for msg, md in channel.recv_fifo(owed, first_k=len(owed), timeout=self._task_timeout_s()):
            if not msg:
                break
            _take(md)
            yield msg, md
        if _owed():  # _sim_owed_replies stops holding the vclock for it
            gave_up.update(_owed())
            logger.warning(f"[SIM_BARRIER_FAILSAFE] round={getattr(self, '_round', -1)} "
                           f"no reply from {[e[-4:] for e in _owed()]} within the task timeout")

    def _sim_gate_is_safe(self, bmin, inflight_items) -> bool:
        """True iff buffered minimum `bmin` is safe to commit now, using only
        already-known state (no real-time wait needed).

        `inflight_items` is (end, exp) pairs for in-flight ends not yet
        buffered/committed, pre-filtered by the caller. `exp` is `None` for
        an end whose delay isn't cached yet, which forces the conservative
        `False` (mirrors `_sim_recv_timeout_s`'s None-if-unseen convention).

        Returns False if `bmin` is None or any item's `exp` is None --
        caller falls through to the normal blocking ingest-then-recheck path.
        Otherwise True iff no known in-flight end is expected to complete
        before `bmin` (same check `_sim_recv_min`/`_sim_recv_min_grad`
        already do after ingest; this makes it available before, so a
        provably-safe pass can skip the wait)."""
        if bmin is None:
            return False
        min_stuck = None
        for _end, exp in inflight_items:
            if exp is None:
                return False
            if min_stuck is None or exp < min_stuck:
                min_stuck = exp
        return min_stuck is None or not (min_stuck + getattr(self, "_sim_order_slack_s", _SIM_ORDER_SLACK_S) < bmin)

    def _sync_sim_recv_first_k(self, channel, ends, first_k):
        """Simulated mode: commit the first_k updates with the SMALLEST
        sim_completion_ts (the k that would physically finish first in real),
        independent of arrival jitter, and advance the virtual clock to the
        k-th smallest. Returns an ascending-sct list of (msg, metadata); also
        stamps each committed end's PROP_CLIENT_TASK_TRAIN_DURATION from SIM_CLIENT_TASK_TRAIN_DURATION_S
        so OORT/REFL see the correct simulated speed.

        Sync aggregation is order-independent (weighted average), so parity only
        requires the right *set* of k committers and the round duration.

        E.1: applies the availability send-gate (_sim_withhold_if_unavail) to
        each popped update so trainers that went UN_AVL before their completion
        have their update held and delivered stale at delivery_ts. After the
        first_k barrier loop, drains _sim_buffer for any withheld updates now
        due (re-injected stale bonus; E.2 accept-stale for feddance/FedAvg).
        Gate off (trainer_event_dict=None) ⇒ byte-identical to prior behaviour.
        """
        # E.1: re-inject withheld updates whose delivery_ts ≤ current vclock
        # into self._sim_buffer (no-op when gate is off).
        self._sim_reinject_ready_withheld()

        # Barrier: drain the whole selected set in one recv_fifo pass, then pick
        # the first_k smallest sim_completion_ts (never before a smaller is in).
        buf = SimReorderBuffer()
        _held = getattr(self, "_withheld_slot_held", ())  # FX-N37: held picks return via reinject
        # FX-D113: over-quota updates carry to the next barrier, as real's rxq keeps them.
        _carry = getattr(self, "_sim_sync_carry", {})
        self._sim_sync_carry = {}
        _carried_wd = getattr(self, "_sim_sync_carry_withheld", set())  # FX-D130
        self._sim_sync_carry_withheld = set()
        for e, (c_sct, c_item) in _carry.items():
            if channel.has(e):
                buf.add(e, c_sct, c_item)
        # FX-D127: don't probe picks that owe nothing (each cost max(D) of wall).
        _done = self._sync_owes_nothing(channel) if getattr(self, "_sync_wait_k_on", lambda: False)() else ()
        ends = [e for e in ends if channel.has(e) and e not in _held and e not in _carry and e not in _done]
        barrier_t0 = time.time()
        drained_all = True
        if ends:
            received = set()
            for msg, md in self._sim_barrier_recv(channel, ends):
                end = md[0]
                received.add(end)
                prepared = self._prepare_simulated_update(channel, end, msg, md)
                if prepared is None:
                    continue
                msg, md = prepared
                self._note_sim_known_delay(end, msg)
                sct = msg.get(MessageType.SIM_COMPLETION_TS)
                sct = float(sct) if sct is not None else self._vclock.now
                buf.add(end, sct, (msg, md))
            drained_all = all(e in received for e in ends)
            if not drained_all and getattr(self, "require_complete_sim_cohort", False):
                missing = sorted(e for e in ends if e not in received)
                raise TimeoutError(f"Sync cohort incomplete; missing trainer responses: {missing}")
        self._validate_simulated_quorum(channel, buf, first_k)
        barrier_wait = time.time() - barrier_t0
        if ends:
            logger.info(
                f"[SIM_BARRIER] round={getattr(self, '_round', -1)} probed={len(ends)} "
                f"first_k={first_k} barrier_wait_s={barrier_wait:.3f} "
                f"buf_depth={len(buf)}"
            )

        # Drain buf (fresh updates from current cohort), applying the send-gate.
        # Pop smallest-sct first; try to fill first_k even when some are withheld.
        all_popped = []
        while True:
            p = buf.pop_min()
            if p is None:
                break
            all_popped.append(p)

        committed = []
        n_k = 0  # commits counting to first_k
        _cap = self._sim_checkin_horizon(channel)
        _lookahead = str(getattr(getattr(getattr(self, "config", None), "hyperparameters", None),
                                 "sim_reinject_lookahead", True)).lower() == "true"
        for end, sct, (msg, md) in all_popped:
            if sct > _cap:  # F42-T12 (d): the next check-in can open this version first; real's window timer won't wait
                self._sim_sync_carry[end] = (sct, (msg, md))
                channel.set_end_property(end, PROP_SIM_COMPLETION_TS, sct)
                if end in _carried_wd:
                    self._sim_sync_carry_withheld.add(end)
                continue
            if _lookahead and n_k < first_k:  # FX-D194: a delivery due by this sct lands first, in this version
                n_k += self._sync_sim_commit_due_withheld(channel, sct, committed, first_k - n_k)
            if n_k >= first_k:
                self._sim_sync_carry[end] = (sct, (msg, md))
                channel.set_end_property(end, PROP_SIM_COMPLETION_TS, sct)
                if end in _carried_wd:
                    self._sim_sync_carry_withheld.add(end)
                continue
            # Lazy deserialize before gate check (payload may be needed for stash).
            materialize_weights(msg)
            # E.1: send-gate — withhold if trainer is UN_AVL at completion (a carried delivery already passed it).
            _wd = self._sim_take_withheld_delivering(end) if end in _carried_wd else None
            if _wd is None and self._sim_withhold_if_unavail(channel, end, sct, (msg, md)):
                continue
            self._advance_sim_clock(sct)
            if _wd is not None:
                self._emit_withheld_delivery(end, msg, _wd[0], _wd[1])
                self._sim_ready_ts = {**getattr(self, "_sim_ready_ts", {}), end: float(sct)}
            _sst = channel.get_end_property(end, PROP_SIM_SEND_TS)
            _srd = msg.get(MessageType.SIM_CLIENT_TASK_TRAIN_DURATION_S)
            if _srd is not None:
                channel.set_end_property(end, PROP_CLIENT_TASK_TRAIN_DURATION,
                                         timedelta(seconds=float(_srd)))
            elif _sst is not None:
                channel.set_end_property(end, PROP_CLIENT_TASK_TRAIN_DURATION,
                                         timedelta(seconds=max(0.0, sct - float(_sst))))
            logger.info(
                f"[SYNC_SIM_RECV] committed {end[-4:]} sct={sct:.1f} "
                f"T_v={self._vclock.now:.1f}"
            )
            committed.append((msg, md))
            n_k += 1

        # E.1 / E.2: drain withheld-delivery bonus. After the barrier advances the
        # clock, re-inject any newly-due entries, then commit them as stale bonus
        # updates (accept-stale; no new scalar — E.2 for feddance/FedAvg).
        self._sim_reinject_ready_withheld()
        while True:
            wh = self._sim_buffer.pop_min()
            if wh is None:
                break
            wend, wdts, (wmsg, wmd) = wh
            _counts = self._sync_wait_k_on() and self._sim_counts_to_k(wmsg)
            if _counts and n_k >= first_k:
                # FX-D122: co-due deliveries past K carry; real's version closes at the K-th arrival.
                # FX-D130: commits later as a withheld delivery; slot held until then.
                self._sim_sync_carry[wend] = (wdts, (wmsg, wmd))
                if channel.has(wend):
                    channel.set_end_property(wend, PROP_SIM_COMPLETION_TS, wdts)
                self._sim_sync_carry_withheld.add(wend)
                continue
            self._sync_sim_commit_withheld(channel, wend, wdts, wmsg, wmd, committed)
            n_k += bool(_counts)

        return committed

    def _sync_sim_commit_due_withheld(self, channel, horizon, committed, room) -> int:
        """FX-D194: commit withheld deliveries due by `horizon` before the fresh update there; returns how many count to K."""
        self._sim_reinject_ready_withheld(horizon=horizon)
        counted = 0
        while counted < room and (ts := self._sim_buffer.peek_min_ts()) is not None and ts <= horizon:
            wend, wdts, (wmsg, wmd) = self._sim_buffer.pop_min()
            self._sync_sim_commit_withheld(channel, wend, wdts, wmsg, wmd, committed)
            counted += bool(self._sync_wait_k_on() and self._sim_counts_to_k(wmsg))
        return counted

    def _sync_sim_commit_withheld(self, channel, wend, wdts, wmsg, wmd, committed) -> None:
        """Commit one re-injected withheld delivery at its delivery_ts."""
        materialize_weights(wmsg)
        # Batch 3 T3.5 (K11): advance before emitting, matching asyncfl's
        # existing order — see _emit_withheld_delivery's docstring for why
        # this specific advance is provably a no-op here either way, but
        # the uniform ordering is kept as a defensive rule across stacks.
        _wd = self._sim_take_withheld_delivering(wend)
        self._advance_sim_clock(wdts)
        if _wd is not None:
            self._emit_withheld_delivery(wend, wmsg, _wd[0], _wd[1])
        _srd = wmsg.get(MessageType.SIM_CLIENT_TASK_TRAIN_DURATION_S)  # FX-D124: as the fresh loop stamps
        if _srd is not None:
            channel.set_end_property(wend, PROP_CLIENT_TASK_TRAIN_DURATION, timedelta(seconds=float(_srd)))
        self._sim_ready_ts = {**getattr(self, "_sim_ready_ts", {}), wend: float(wdts)}
        logger.info(
            f"[SYNC_WITHHELD_DELIVER] end={str(wend)[-4:]} "
            f"delivery_ts={wdts:.1f} T_v={self._vclock.now:.1f}"
        )
        committed.append((wmsg, wmd))

    def _sim_counts_to_k(self, msg) -> bool:
        """FX-D156: a due stale delivery (never counts to K, FX-N57) lands this pass, before the next selection, as in
        real. `simIngestStalePastK=false` reverts."""
        hp = getattr(getattr(self, "config", None), "hyperparameters", None)
        if str(getattr(hp, "sim_ingest_stale_past_k", True)).lower() != "true" or getattr(self, "_sync_accept_stale", False):
            return True
        ver = msg.get(MessageType.MODEL_VERSION)
        return ver is None or ver >= self._round

    @staticmethod
    def _barrier_anchored_lags(durs):
        """Real U6 visibility lag per update for a strict SYNC BARRIER:
        ``lag_i = max_completion - completion_i`` over the round, where completion =
        ``WALL_SEND_TS`` (absolute, as sim's ``sct``; FX-D151). The barrier is the round's latest completion;
        an early finisher's update waits that gap for the cohort before the single
        post-loop aggregation applies all K. ``None``-safe (missing WALL_SEND_TS)."""
        present = [d for d in durs if d is not None]
        barrier = max(present) if present else None
        return [
            (barrier - d) if (d is not None and barrier is not None) else None
            for d in durs
        ]

    def _update_visibility_lag(self, ready_sct, arrival_wall):
        """(ready_ts, committed_ts, lag_s) for one update, in the aggregator's
        OWN clock. READY = when the update became available to aggregate;
        COMMITTED = now (the aggregation point). Sim measures virtual seconds
        (vclock - sct); real measures wall seconds (now - MQTT arrival).

        Per-message and valid for a STREAMING aggregator (oort), which commits each
        update near its own completion so `now - arrival` ~ 0 = correct. NOT valid
        for a strict SYNC BARRIER (feddance/fedavg base): there all K apply at one
        post-loop instant, and `now - arrival` measured per-message tracks arrival
        (collapses to ~0), blind to the within-round barrier wait. That path anchors
        on the single barrier post-loop instead (see `_real_round_durs` in
        `_aggregate_weights`); sim is unaffected (vclock is already the barrier)."""
        if self.simulated:
            committed = float(self._vclock.now)
            if ready_sct is None:
                return None, committed, None
            ready = float(ready_sct)
            return ready, committed, committed - ready
        committed_dt = datetime.now()
        ready_dt = arrival_wall if isinstance(arrival_wall, datetime) else None
        if ready_dt is None:
            return None, committed_dt.timestamp(), None
        return ready_dt.timestamp(), committed_dt.timestamp(), (committed_dt - ready_dt).total_seconds()

    def _prepare_simulated_update(self, channel, end, msg, metadata):
        return msg, metadata

    def _validate_simulated_quorum(self, channel, buffered, first_k):
        pass

    def _on_empty_update(self, end, msg):
        """Real-mode hook: `end` had no data to train on."""

    def _prepare_training_dispatch(self, channel, ends, msg):
        return msg

    def _extra_unavailable_trainers(self):
        return set()

    def _has_simulation_schedule(self):
        return self.trainer_event_dict is not None

    def _weights_for_aggregation(self, msg):
        """Decode accepted updates onto the model device by default."""
        weights = materialize_weights(msg, model_device(self.model))
        return weights_to_model_device(weights, self.model) if weights is not None else None

    def _aggregate_weights(self, tag: str) -> None:
        logger.debug("Agg weights inside top_aggregator syncfl")
        self._round_committed = False  # FX-D10
        channel = self.cm.get_by_tag(tag)
        if not channel:
            return
        _at = agg_timing(self)
        _at.begin()
        _arrivals = getattr(channel, "arrival_seq", 0)  # FX-N77: an idle pass waits for a delivery after this

        total = 0

        # For REFL/Oort with overcommitment: wait for aggGoal responses, not all selected
        agg_goal = self.config.hyperparameters.aggregation_goal
        first_k = agg_goal if agg_goal and agg_goal > 0 else 0

        # RECV state: receive from the in-flight set we already sent to. A
        # buffered selector (random) returns its selected_ends here rather than
        # picking new trainers (SEND would return none once concurrency is full,
        # stalling aggregation); stateless selectors ignore the state.
        # ends() can be None transiently before selections populate (notably in
        # simulated mode where distribute/aggregate run back-to-back) — skip and
        # retry rather than crash on len(None).
        _wait_k = self._sync_wait_k_on() and first_k > 0
        if _wait_k:  # FX-N37
            ends = sorted(self._sync_awaited(channel))
            first_k -= len(self._sync_accepted_ends())
            total = getattr(self, "_sync_total", 0)
        else:
            ends = channel.ends(VAL_CH_STATE_RECV)
        if not ends:
            if _wait_k and self.simulated:
                self._sim_sync_wait(channel)
                return
            wait_arrival(channel, _arrivals, 0.5)
            return
        logger.debug(
            f"Waiting for first_k={first_k} responses from {len(ends)} selected trainers"
        )

        # simulated: commit k-smallest-sim_completion_ts (reorder by sim time);
        # real: commit the first_k by physical arrival (authentic baseline).
        _t_recv = time.time()
        if self.simulated:
            _resolved_k = first_k if first_k > 0 else len(ends)
            updates = self._sync_sim_recv_first_k(channel, ends, _resolved_k)
        else:
            # B2.0.1: withheld trainers never send, so bound the barrier per trainer (FX-L40).
            updates = channel.recv_fifo(
                self._real_recv_ends(ends), first_k=first_k,
                deadline=self._real_round_recv_deadline(channel, ends, earliest=_wait_k),
            )
            if _wait_k:
                updates = self._real_recv_until_awaited(updates, ends)  # FX-D118

        # receive local model parameters from trainers
        # [U6 real barrier-anchor] Real applies all K updates at ONE post-loop
        # aggregation instant, so each update's true visibility lag is measured
        # against that single barrier — collected here, finalized after the loop.
        _real_round_durs: list = list(getattr(self, "_sync_real_durs", [])) if _wait_k else []
        _sim_round_ready: list = list(getattr(self, "_sync_sim_ready", [])) if _wait_k else []
        # end -> downlink link_* fields (flame.link) for trainers with a cached satellite_index.
        _round_link_extras: dict = {}
        _at.add_recv(time.time() - _t_recv)
        for msg, metadata in _at.iterate(updates):
            end, timestamp = metadata
            _t_msg_start = datetime.now()  # start of per-message processing (vii)
            _real_ready_ts = None  # WALL_SEND_TS (real); set below
            if not msg:
                logger.debug(f"No data from {end}; skipping it")
                continue

            # T3.3 commit-checkpoint belief (real mode only — sim's own commit
            # loop already recorded it inside _sim_withhold_if_unavail).
            if not self.simulated:
                self._record_commit_belief(end)
                self.commit_withheld(end)  # an abandoned trainer's late update arrived
                self._note_real_receipt(end)

            logger.debug(f"received data from {end}")
            channel.set_end_property(end, PROP_SIM_COMPLETION_TS, None)
            channel.set_end_property(end, PROP_ROUND_END_TIME, (round, timestamp))
            _sat_idx = msg.get(MessageType.SATELLITE_INDEX)
            if _sat_idx is not None:
                channel.set_end_property(end, PROP_SATELLITE_INDEX, int(_sat_idx))
            if self.link_runtime_downlink is not None:
                _le = self._link_extra(channel, end, self.link_runtime_downlink)
                if _le is not None:
                    _round_link_extras[end] = _le

            # Send→recv lag: mirrors asyncFL's [SEND_RECV_LAG] so the same
            # post-processing/plots work for both sync and async baselines.
            _send_prop = channel.get_end_property(end, PROP_ROUND_START_TIME)
            if _send_prop is not None:
                # PROP_ROUND_START_TIME is stored as (round, datetime)
                _sent_ts = _send_prop[1] if isinstance(_send_prop, tuple) else _send_prop
                recv_ts = timestamp if isinstance(timestamp, datetime) else datetime.now()
                wall_lag_s = (recv_ts - _sent_ts).total_seconds()
                logger.info(
                    f"[SEND_RECV_LAG] end={end} version={self._round} "
                    f"wall_lag_s={wall_lag_s:.3f}"
                )
                # Base syncfl stack (fedavg/feddance) doesn't set PROP_CLIENT_TASK_TRAIN_DURATION
                # — only the oort overlay does. Fill it with the client's INTRINSIC duration
                # (WALL_SEND - WALL_RECV, §S.dur), NOT wall_lag_s (recv - dispatch) which folds in
                # server waits. (U6 barrier lag below anchors on WALL_SEND_TS, FX-D151.)
                if not self.simulated and channel.get_end_property(end, PROP_CLIENT_TASK_TRAIN_DURATION) is None:
                    _ctd = real_client_task_train_duration(msg, _sent_ts, recv_ts)
                    if _ctd is None:
                        _ctd = timedelta(seconds=wall_lag_s)
                    channel.set_end_property(end, PROP_CLIENT_TASK_TRAIN_DURATION, _ctd)
                # Full per-message lag decomposition into 6 components.
                _wst = msg.get(MessageType.WALL_SEND_TS)   # trainer send (float unix)
                _wrt = msg.get(MessageType.WALL_RECV_TS)   # trainer recv of agg weights (float unix)
                _rcs = msg.get(MessageType.CLIENT_TASK_TRAIN_COMPUTE_S) # modeled compute duration (float s)
                _agg_sent_unix = _sent_ts.timestamp() if hasattr(_sent_ts, "timestamp") else None
                _agg_recv_unix = recv_ts.timestamp() if hasattr(recv_ts, "timestamp") else None
                # U6 "ready" = trainer send (excludes MQTT transit, as sim's sct).
                if _wst is not None:  # FX-D151: absolute, as picks may be dispatched at different times (top-ups)
                    _real_ready_ts = float(_wst)
                _agg_to_trainer = f"{float(_wrt) - _agg_sent_unix:.3f}" if (_wrt and _agg_sent_unix) else "-"
                _compute = f"{float(_rcs):.3f}" if _rcs is not None else "-"
                _post_wait = f"{float(_wst) - float(_wrt) - float(_rcs):.3f}" if (_wst and _wrt and _rcs is not None) else "-"
                _mqtt_lag = f"{_agg_recv_unix - float(_wst):.3f}" if (_wst and _agg_recv_unix) else "-"
                _queue_wait = f"{(_t_msg_start - recv_ts).total_seconds():.3f}"
                _process = f"{(datetime.now() - _t_msg_start).total_seconds():.3f}"
                logger.info(
                    f"[LAG_DECOMP] end={end} version={self._round} "
                    f"wall_lag_s={wall_lag_s:.3f} "
                    f"agg_to_trainer_s={_agg_to_trainer} "
                    f"compute_s={_compute} "
                    f"post_wait_s={_post_wait} "
                    f"mqtt_lag_s={_mqtt_lag} "
                    f"queue_wait_s={_queue_wait} "
                    f"process_s={_process}"
                )
                # MODELED_DELAY_S supersedes TRAINING_BUDGET_S (same value).
                _budget_s = float(msg.get(MessageType.MODELED_DELAY_S) or 0.0)
                if _budget_s > 0:
                    if self.simulated:
                        _sst = channel.get_end_property(end, PROP_SIM_SEND_TS)
                        _sct = msg.get(MessageType.SIM_COMPLETION_TS)
                        if _sst is not None and _sct is not None:
                            _virt_elapsed = float(_sct) - float(_sst)
                            if _virt_elapsed > _budget_s:
                                logger.warning(
                                    f"[TIMING_OVERRUN_AGG] {end[-4:]} ver={self._round} "
                                    f"budget={_budget_s:.1f}s overrun: "
                                    f"virtual_elapsed={_virt_elapsed:.2f}s "
                                    f"(excess={_virt_elapsed - _budget_s:.2f}s). "
                                    f"Reduce trainers-per-GPU or add GPUs."
                                )
                    else:
                        if wall_lag_s > _budget_s + _NETWORK_SLACK_S:
                            logger.warning(
                                f"[TIMING_OVERRUN_AGG] {end[-4:]} ver={self._round} "
                                f"budget={_budget_s:.1f}s+slack={_NETWORK_SLACK_S:.1f}s "
                                f"overrun: wall_lag={wall_lag_s:.2f}s "
                                f"(excess={wall_lag_s - _budget_s - _NETWORK_SLACK_S:.2f}s). "
                                f"Reduce trainers-per-GPU or add GPUs."
                            )

            logger.debug(f"received message in agg_weights keys={list(msg or ())} from {end}")

            # Lazy-deserialize: restore the tensor from WEIGHTS_BYTES if the sim
            # barrier didn't already (real sync arrives here with bytes). Default
            # None so an eval-only/malformed message can't UnboundLocalError.
            weights = self._weights_for_aggregation(msg)
            _why = nonfinite_reason(msg, weights, nonfinite_hp(self))
            if _why:  # FX-D111: a failed task: not aggregated, not counted to K, utility not recorded
                nonfinite_reject(end, _why, self._round, msg.get(MessageType.MODEL_VERSION))
                weights = None
                msg.pop(MessageType.STAT_UTILITY, None)
                self._sync_failed_ends().add(end)  # FX-D120

            if MessageType.DATASET_SIZE in msg:
                count = msg[MessageType.DATASET_SIZE]

            if MessageType.DATASAMPLER_METADATA in msg:
                self.datasampler.handle_metadata_from_trainer(
                    msg[MessageType.DATASAMPLER_METADATA],
                    end,
                    channel,
                )

            stat_utility = 0
            if MessageType.STAT_UTILITY in msg:
                # Believed (PROP_STAT_UTILITY before overwrite) vs actual (incoming)
                # client utility — selector-belief staleness
                # (believed-vs-actual; emitted for every baseline).
                if telemetry.is_enabled():
                    _believed = channel.get_end_property(end, PROP_STAT_UTILITY)
                    _mv = msg.get(MessageType.MODEL_VERSION)
                    ev, f = build_utility_belief(
                        round_num=self._round,
                        end_id=end,
                        believed=float(_believed) if _believed is not None else None,
                        actual=float(msg[MessageType.STAT_UTILITY]),
                        staleness=(self._round - _mv) if _mv is not None else None,
                        time_mode="sim" if self.simulated else "real",
                    )
                    telemetry.emit(ev, **f)
                channel.set_end_property(
                    end, PROP_STAT_UTILITY, msg[MessageType.STAT_UTILITY]
                )
                stat_utility = msg[MessageType.STAT_UTILITY]

            if MessageType.LOCAL_ACCURACY in msg:
                channel.set_end_property(
                    end, PROP_LOCAL_ACCURACY, msg[MessageType.LOCAL_ACCURACY]
                )

            logger.debug(f"{end}'s parameters trained with {count} samples")

            _trained_ver = msg.get(MessageType.MODEL_VERSION, self._round)
            self._note_returned_version(end, _trained_ver)
            if weights is not None and self._round - _trained_ver > 0 and not getattr(self, "_sync_accept_stale", False):
                # FX-N57: a sync baseline (FedAvg, FedDance) takes no stale update; it neither aggregates nor counts to K.
                logger.info(f"[MSG_SKIP] stale update from {end[-4:]} (trained v{_trained_ver}, now v{self._round})")
                weights = None
            _accepted = weights is not None and count > 0
            if _accepted:
                total += count
                # Stamp the trained-on version so staleness = self._round - version is
                # real; without it version defaults to 0 and staleness == round number.
                tres = TrainResult(weights, count, version=_trained_ver)
                _cs0 = time.time()
                self.cache[end] = tres   # in-memory (MemCache)
                if _wait_k:
                    self._sync_accepted_ends().add(end)
                self._agg_cache_store_s = (
                    getattr(self, "_agg_cache_store_s", 0.0) + time.time() - _cs0)


                update_staleness_val = self._round - tres.version

                # Populate round statistics vars
                self._round_update_values["staleness"].append(update_staleness_val)
                self._round_update_values["stat_utility"].append(stat_utility)
                # commit-timeliness: ready->committed lag. Sim's vclock is already at the round
                # barrier (max sct), so per-message `vclock - sct` is the within-round wait. Real
                # applies all K at one post-loop instant, so it anchors on that single barrier
                # (deferred to `_real_round_durs`); a per-message `now() - arrival` here would
                # track arrival and collapse to ~0, blind to the barrier wait.
                if self.simulated:
                    # FX-D124: ready = delivery for a held update; lag is taken at the round close below.
                    _sim_round_ready.append(getattr(self, "_sim_ready_ts", {}).pop(end, msg.get(MessageType.SIM_COMPLETION_TS)))
                else:
                    _real_round_durs.append(_real_ready_ts)
                # PROP_CLIENT_TASK_TRAIN_DURATION is only populated by the Oort stack; on the
                # base (fedavg / feddance) flow it's unset -> guard against None.
                _rd = channel.get_end_property(end_id=end, key=PROP_CLIENT_TASK_TRAIN_DURATION)
                self._round_update_values["trainer_speed"].append(
                    _rd.total_seconds() if _rd is not None else 0.0
                )

            if channel._selector is not None:
                channel._selector.on_update_received(end, msg, self._round, accepted=_accepted)
            if _wait_k and not _accepted:
                self._avail_free_slot_ledger(channel, end)
                if msg.get(MessageType.DATASET_SIZE) == 0 and not self.simulated:
                    self._on_empty_update(end, msg)
                
        if _wait_k and len(self._sync_accepted_ends()) < agg_goal:
            # FX-N37: no commit below K; the cache carries, distribute replaces timed-out picks.
            self._sync_total, self._sync_real_durs, self._sync_sim_ready = total, _real_round_durs, _sim_round_ready
            logger.info(f"[SYNC_WAIT_K] round={self._round} accepted={len(self._sync_accepted_ends())}/{agg_goal}")
            if self.simulated:
                self._sim_sync_wait(channel)
            return

        logger.debug(f"received {len(self.cache)} trainer updates in cache")

        # [U6 real barrier-anchor] Finalize real visibility lag against the single round barrier:
        # lag_i = max_completion - completion_i over this round's updates (completion = WALL_SEND
        # - dispatch). Matches sim's vclock - sct (the barrier is the latest completion): an early
        # finisher waits this long for the cohort before the one post-loop aggregation applies it.
        if not self.simulated and _real_round_durs:
            self._round_update_values["update_visibility_lag_s"] = (
                self._barrier_anchored_lags(_real_round_durs)
            )
        if self.simulated and _sim_round_ready:  # FX-D124: same barrier anchor as real
            self._round_update_values["update_visibility_lag_s"] = (
                self._barrier_anchored_lags([None if r is None else float(r) for r in _sim_round_ready])
            )

        if telemetry.is_enabled() and self.cache:  # empty cache = no round (FX-D10)
            agg_obs = {}
            for eid in list(self.cache):
                _rd = channel.get_end_property(end_id=eid, key=PROP_CLIENT_TASK_TRAIN_DURATION)
                if _rd is not None:
                    agg_obs[eid] = _rd.total_seconds() if hasattr(_rd, "total_seconds") else _rd
            ev, fields = build_agg_round(
                round_num=self._round,
                in_flight=len(channel.ends(VAL_CH_STATE_RECV) or []),
                staleness=list(self._round_update_values.get("staleness", [])),
                stat_utility=list(self._round_update_values.get("stat_utility", [])),
                trainer_speed_s=list(
                    self._round_update_values.get("trainer_speed", [])
                ),
                contributing_trainers=list(self.cache),  # diskcache iterates keys
                agg_observed_s=agg_obs or None,
                extra={
                    "vclock_now": getattr(self, "vclock_now", None),
                    "update_visibility_lag_s": list(
                        self._round_update_values.get("update_visibility_lag_s", [])
                    ),
                    **({"link": _round_link_extras} if _round_link_extras else {}),
                },
            )
            telemetry.emit(ev, **fields)

        self._compute_aggregator_stats()
        if self._round % 5 == 0:
            logger.debug(f"_agg_training_stats: {self._agg_training_stats}")
        self._reset_aggregator_stats()

        self._contributors_seen = getattr(self, "_contributors_seen", set()) | set(self.cache)  # FX-N133: serveEma's n
        # optimizer conducts optimization (in this case, aggregation)
        _opt0 = time.time()
        # An empty cache commits nothing, whatever the optimizer returns (FX-L28).
        global_weights = self.optimizer.do(
            deepcopy(self.weights),
            self.cache,
            total=total,
            num_trainers=len(channel.ends(VAL_CH_STATE_RECV) or []),
        ) if self.cache else None
        # [AGG_COMMIT_TIMING] per-round aggregate cost (sync aggregates the whole
        # cache once/round): cache store (in-memory) + optimizer + weight deepcopy.
        logger.info(
            f"[AGG_COMMIT_TIMING] round={self._round} "
            f"cache_store_s={getattr(self, '_agg_cache_store_s', 0.0):.4f} "
            f"optimizer_s={time.time() - _opt0:.4f}"
        )
        self._agg_cache_store_s = 0.0
        if global_weights is None:
            logger.debug("failed model aggregation")
            self._drop_superseded_returns(channel)
            if channel._selector is not None:
                channel._selector.on_round_completed(channel._ends, self._round)
            time.sleep(1)
            return

        self.weights = global_weights
        self._update_model()
        self._round_committed = True
        self._sync_accepted_ends().clear()
        self._sync_failed_ends().clear()
        self._sync_total, self._sync_real_durs, self._sync_sim_ready = 0, [], []

        self._drop_superseded_returns(channel)
        if channel._selector is not None:
            channel._selector.on_round_completed(channel._ends, self._round)
        _at.emit(self._round, time.time() - _opt0, self.simulated, getattr(self, "vclock_now", None))

    def put(self, tag: str, task_to_perform: str = "train") -> None:
        """Set data to remote role(s)."""
        logger.info(
            f"Sync distributing weights with task_to_perform = {task_to_perform}"
        )
        if tag == TAG_DISTRIBUTE:
            self.dist_tag = tag
            self._distribute_weights(tag, task_to_perform)

    def _mark_join_barrier_done(self) -> None:
        """Latch the one-shot join barrier and re-anchor the real-mode trace-read
        origin to "now" (round-0 start), not aggregator __init__.

        `agg_start_time_ts` is stamped at __init__, before the join wait runs.
        Sim is unaffected (`_avail_now()` reads `_vclock.now`, which only
        starts advancing at round-0 selection). Real reads `time.time() -
        agg_start_time_ts`, so without this re-anchor the join wait (~300s
        wall at n=300, real OS process spawn/connect) is silently baked into
        every trace read -- real ends up ~300s ahead of sim/ground-truth (see
        UNAVAILABILITY_DESIGN.md's B2.0.3). Self-correcting to however long
        the join actually takes.
        """
        self._join_barrier_done = True
        self._run_start_wall_ts = time.time()  # FX-D15: sim wall ceiling excludes startup
        if not self.simulated:
            self.agg_start_time_ts = time.time()

    send_origin_at_join = True  # FX-N45; fwdllm opts out

    def _send_trace_origin(self, channel) -> None:
        """FX-N45: real trainers start their trace clock at the join barrier, not their first dispatch."""
        if self.simulated or not self.send_origin_at_join:
            return
        if telemetry.is_enabled():
            telemetry.emit(EVENT_TRACE_ORIGIN, origin_ts=self.agg_start_time_ts)
        payload = channel.dumps({MessageType.AGG_START_TS: self.agg_start_time_ts})
        for end in list(channel._ends):
            channel.send_payload(end, payload)
        logger.info(f"[TRACE_ORIGIN] sent to {len(channel._ends)} trainers")

    def _await_min_trainers(self, channel) -> None:
        """One-shot startup barrier: block until ``min_trainers_to_start`` ends
        have joined the channel before the first selection.

        Trainers are real processes that spawn + join over wall-clock time in
        BOTH real and simulated mode — simulated only virtualizes training
        *sleeps*, not process startup. Without this barrier, simulated mode races
        through the early rounds before the cohort finishes joining, so the
        selector picks from a partially-joined pool and selection diverges from
        real (which, pacing at true speed, sees the full pool by then). Waiting
        for the same join threshold in both modes makes the candidate set — and
        hence the seeded selection — match. Bounded by a timeout so a crashed or
        slow trainer cannot deadlock startup; runs once (it is a startup-only
        concern, and gating every round would stall on any mid-run dropout)."""
        if getattr(self, "_join_barrier_done", False):
            return
        min_start = getattr(self.config.hyperparameters, "min_trainers_to_start", None)
        if not min_start or int(min_start) <= 0:
            self._mark_join_barrier_done()
            self._send_trace_origin(channel)
            return
        min_start = int(min_start)
        # Allow override: large cohorts (e.g. n300 at sleep_between_spawns=1s take
        # ~5 min to all spawn/join) need a longer wait than the default.
        timeout_s = float(getattr(
            self.config.hyperparameters, "min_trainers_join_timeout_s",
            MIN_TRAINERS_JOIN_TIMEOUT_S))
        deadline = time.time() + timeout_s
        seen, beat = set(), 0.0
        while time.time() < deadline:
            ends = set(channel._ends)
            n = len(ends)
            if n >= min_start:
                logger.info(f"[JOIN_BARRIER] {n}/{min_start} trainers joined; starting")
                self._mark_join_barrier_done()
                self._send_trace_origin(channel)
                return
            if ends != seen or time.time() - beat > 30:  # each join by id, else a 30s heartbeat
                logger.info(f"[JOIN_BARRIER] waiting for {min_start} trainers to join; have {n}; "
                            f"+{sorted(e[-4:] for e in ends - seen)} -{sorted(e[-4:] for e in seen - ends)}")
                seen, beat = ends, time.time()
            time.sleep(1.0)
        logger.warning(
            f"[JOIN_BARRIER] timed out after {timeout_s:.0f}s; "
            f"proceeding with {len(channel._ends)}/{min_start} trainers: {sorted(e[-4:] for e in channel._ends)}"
        )
        self._mark_join_barrier_done()
        self._send_trace_origin(channel)

    @timer_decorator
    def _inject_oracle_utilities(self, channel, task_to_perform: str) -> None:
        """Hook: overwrite candidate stat-utility with true current values before
        selection (per-baseline online oracle). No-op in the base; example
        aggregators that know the dataset override it. Must never raise."""
        return

    def _sync_wants_picks(self, channel, desired: int = 0, picked=()) -> bool:
        """F42-T1: whether this version still misses picks (a check-in window opens only then); `picked` = this selection's
        picks, not yet stamped in flight."""
        if not self._sync_wait_k_on():
            return True
        desired = desired or getattr(channel._selector, "num_of_ends", None) or self.config.hyperparameters.aggregation_goal or 1
        fresh = self._sync_version_inflight(channel) | set(picked)
        return desired - len(fresh) - len(self._sync_accepted_ends()) > 0

    def _sim_checkin_horizon(self, channel) -> float:
        """F42-T12 (d): while this version still misses picks under check-in, its next check-in may fill the window; a sim
        drain stops there instead of jumping to a straggler's completion. `simCheckinDrainCap=false` reverts."""
        hp = getattr(getattr(self, "config", None), "hyperparameters", None)
        if (getattr(self, "_knowledge", lambda: None)() != "checkin"
                or str(getattr(hp, "sim_checkin_drain_cap", True)).lower() != "true" or not self._sync_wants_picks(channel)):
            return math.inf
        nxt = self._next_avail_vclock()
        return math.inf if nxt is None else nxt

    def _sim_sync_wait(self, channel):
        idle = (set(channel._ends) - self._avail_inflight_ends(channel)
                - set(self.get_curr_task_ineligible_trainers("train"))
                - set(self._task_version_keys(channel, "train"))
                - self._extra_unavailable_trainers())
        if idle:
            return  # let the dispatcher replace completed/failed attempts before jumping time
        return super()._sim_sync_wait(channel)

    def _sync_wait_k_plan(self, channel, num_eligible: int, threshold: int):
        """FX-N37: (picks, eligible needed to dispatch) for this version's missing slots; None when none are missing."""
        desired = getattr(channel._selector, "num_of_ends", getattr(channel._selector, "c", threshold))
        fresh = self._sync_version_inflight(channel)
        # Older responses still holding a slot also consume concurrency.
        occupied = self._avail_inflight_ends(channel) | fresh | self._sync_accepted_ends()
        need = desired - len(occupied)
        if need <= 0 or (fresh and num_eligible == 0):
            return None
        if fresh or getattr(self.config.hyperparameters, "sync_partial_dispatch", False):  # mid-round, or FX-D148
            need = min(need, num_eligible)
        return need, max(1, min(need, len(channel._ends)))

    def _await_training_channel(self, channel):
        channel.await_join()

    def _distribute_weights(self, tag: str, task_to_perform: str = "train") -> None:
        # data_id / iteration_per_data_id are FwdLLM-only; default them so
        # non-FwdLLM aggregators (fedavg, feddance) on this base stack don't
        # AttributeError here.
        self.fwd_llm_stage = FwdLLMStage(
            self._round,
            getattr(self, "data_id", 0),
            getattr(self, "iteration_per_data_id", 0),
        )

        channel = self.cm.get_by_tag(tag)
        if not channel:
            logger.debug(f"channel not found for tag {tag}")
            return

        # this call waits for at least one peer to join this channel
        self._await_training_channel(channel)
        # then wait for the configured cohort so real/sim select from the same pool
        self._await_min_trainers(channel)

        # before distributing weights, update it from global model
        self._update_weights()

        # C.3: free slots stalled past 90s since dispatch, both modes (no-op when the gate is off).
        self._abandon_stalled(channel)
        # D.1: for availability_aware baselines, proactively free any in-flight
        # slot the trace now shows as UN_AVL -- no 90s wait. Both modes: trace-read
        # eviction has no real-mode equivalent (unlike the abandon above), so
        # gating it sim-only left real-mode felix runs with no way to drop a
        # stalled UN_AVL trainer from recv_ends (see Batch 4 finding 1,
        # UNAVAILABILITY_DESIGN.md). No-op here (refl/feddance's
        # proactive_inflight_evict is False), kept for symmetry with asyncfl.
        self._sim_evict_unavail_inflight(channel)

        # E.1: oracular gate — build the unavailability list for this selection.
        if self.trainer_event_dict is not None:
            curr_unavail_trainer_list = self.get_curr_task_ineligible_trainers(
                task_to_perform, want=self._sync_wants_picks(channel)
            )
            # invariant 2: a trainer with a withheld update stays out of the
            # eligible pool until its delivery_ts.
            _wh, _ow = self.withheld_held_ends(), self.real_owed_held_ends(channel)
            _held_withheld = _wh | _ow
            if _held_withheld:
                curr_unavail_trainer_list = list(
                    set(curr_unavail_trainer_list) | _held_withheld
                )
        else:
            curr_unavail_trainer_list = []
            _wh = _ow = set()
        curr_unavail_trainer_list = list(set(curr_unavail_trainer_list) | self._extra_unavailable_trainers())
        _invisible = self._link_invisible_ends(channel)
        if _invisible:
            curr_unavail_trainer_list = list(set(curr_unavail_trainer_list) | _invisible)
        channel.set_curr_unavailable_trainers(
            trainer_unavail_list=curr_unavail_trainer_list
        )
        # Stamp PROP_AVL_STATE so emit_selection's avail_composition/per_trainer
        # reflect the oracular read instead of staying all-UNKNOWN.
        self._avail_stamp_end_states(channel)
        self._stamp_exclusions(channel, task_to_perform, withheld=_wh, owed=_ow,
                               unavail=set(curr_unavail_trainer_list))

        # Per-baseline online oracle: overwrite candidate stat-utility with the
        # TRUE current value (computed from the just-updated global model) before
        # the selector ranks. No-op unless oracle_utility_injection is enabled.
        self._inject_oracle_utilities(channel, task_to_perform)

        # Expose current availability-timeline time to selector so it can attach
        # it to selection events (C.6.1 — mirrors the same exposure in
        # oort/asyncfl top_aggregators). _avail_now() covers both modes (sim
        # vclock / real wall-elapsed-since-agg_start) — real used to be skipped
        # here, leaving real selection events with no shared time-base and
        # forcing parity's A4dur to fall back to a wrong, join-ramp-skewed
        # origin (ts of first selection event, not agg_start).
        channel.properties["vclock_now"] = self._avail_now()

        logger.debug(
            f"Sending weights to trainers with task_to_perform = {task_to_perform}"
        )

        # F.2: Pre-selection threshold check — return-early if pool is scarce.
        # Threshold = agg_goal: sync FL must have exactly agg_goal eligible trainers
        # before starting a round. Random selector (fwdllm syncfl) uses this same
        # aggregator; the pre-selection threshold ensures it is never called with
        # fewer than agg_goal eligible trainers.
        _agg_goal = self.config.hyperparameters.aggregation_goal
        _threshold = _agg_goal if _agg_goal and _agg_goal > 0 else 1
        _in_flight = getattr(channel._selector, 'selected_ends', set())
        if not isinstance(_in_flight, set):
            _in_flight = set(_in_flight) if _in_flight else set()
        _version_keys = self._task_version_keys(channel, task_to_perform)
        num_eligible = len(
            set(channel._ends.keys()) - set(curr_unavail_trainer_list) - _in_flight
            - set(_version_keys)
        )

        _need = None
        if self._sync_wait_k_on():
            _plan = self._sync_wait_k_plan(channel, num_eligible, _threshold)
            if _plan is None:
                return
            _need, _threshold = _plan

        # Selection can also be empty when a selector cannot fill its own cohort.
        selected_ends = []
        if num_eligible >= _threshold:
            # SEND state fills the selector's requested concurrency.
            selected_ends = channel.ends(
                VAL_CH_STATE_SEND, task_to_perform, agg_version_key=self.version_key,
                trainer_version_keys=_version_keys, num_to_select=_need,
            )
            self.checkin_after_select(channel, selected_ends)  # F42-T1
        if not selected_ends:
            if self.simulated and self._has_simulation_schedule():
                answered = getattr(self, "_sim_answered_sst", {})
                carry = getattr(self, "_sim_sync_carry", {})
                held = self.withheld_held_ends()
                if any(e not in carry and e not in held
                       and answered.get(e) != self._avail_send_ts(channel, e)
                       for e in self._avail_inflight_ends(channel)):
                    return  # receive physical work before advancing simulated time
                _nxt = self._sim_starvation_wake(channel)  # FX-D182
                completions = [sct for sct, _ in carry.values() if sct > self._vclock.now]
                if completions:
                    _nxt = min(completions + ([_nxt] if _nxt is not None else []))
                _budget = float(
                    getattr(self.config.hyperparameters, "max_experiment_runtime_s", float("inf"))
                )
                if _nxt is not None and _nxt > self._vclock.now and self._vclock.now < _budget:
                    self._vclock.advance(min(_nxt, _budget))
                    self._abandon_stalled(channel)
                    curr_unavail_trainer_list = self.get_curr_task_ineligible_trainers(
                        task_to_perform
                    )
                    _held = self.withheld_held_ends() | self.real_owed_held_ends(channel)
                    if _held:
                        curr_unavail_trainer_list = list(
                            set(curr_unavail_trainer_list) | _held
                        )
                    channel.set_curr_unavailable_trainers(
                        trainer_unavail_list=curr_unavail_trainer_list
                    )
                    self._avail_stamp_end_states(channel)
                    channel.properties["vclock_now"] = self._vclock.now
                    logger.info(
                        f"[SIM_STARVATION] round={self._round} eligible={num_eligible} "
                        f"< {_threshold}; vclock→{_nxt}"
                    )
                else:
                    # Trace horizon or budget reached — stop instead of spinning.
                    self._work_done = True
                    logger.info(
                        f"[SIM_STARVATION] trace horizon or budget reached at "
                        f"vclock={self._vclock.now:.1f}s (nxt={_nxt}, "
                        f"budget={_budget:.0f}s, round={self._round}); stopping run. "
                        f"num_eligible={num_eligible} threshold={_threshold} "
                        f"total_ends={len(channel._ends)} "
                        f"unavail={len(curr_unavail_trainer_list)} "
                        f"in_flight={len(_in_flight)} "
                        f"in_flight_ids={sorted(_in_flight)}"
                    )
            else:
                _max_rt = getattr(self.config.hyperparameters, "max_experiment_runtime_s", None)
                if _max_rt:
                    _wall_elapsed = time.time() - self.agg_start_time_ts
                    if _wall_elapsed >= float(_max_rt):
                        self._work_done = True
                        logger.info(
                            f"max_experiment_runtime_s={_max_rt}s reached "
                            f"(wall_elapsed={_wall_elapsed:.0f}s) at round {self._round}; "
                            f"stopping run."
                        )
                        return
                time.sleep(0.5)
            return

        # The selected cohort is ready for one shared model broadcast.
        datasampler_metadata = self.datasampler.get_metadata(self._round, selected_ends)

        # Same model goes to every recipient this round; build + serialize once.
        _sim_send_ts = self._sim_send_stamp()
        msg = {
            MessageType.WEIGHTS_BYTES: pack_weights(self.weights),  # FX-N77
            MessageType.ROUND: self._round,
            MessageType.DATASAMPLER_METADATA: datasampler_metadata,
            MessageType.MODEL_VERSION: self._round,
            MessageType.TASK_TO_PERFORM: task_to_perform,
        }
        if self.simulated:
            msg[MessageType.SIM_SEND_TS] = _sim_send_ts
        else:
            # T3.0: broadcast the trace-read origin so a trainer's own wall-clock
            # availability lookups anchor to the SAME point the aggregator uses
            # (post-join-barrier-reanchor), not a per-trainer local origin.
            msg[MessageType.AGG_START_TS] = self.agg_start_time_ts
        if self.simulated:
            msg[MessageType.SIM_WALL_SEND_TS] = time.time()  # FX-D108
            msg[MessageType.SIM_FANOUT] = [str(e) for e in selected_ends]  # FX-D191: send order
        msg = self._prepare_training_dispatch(channel, selected_ends, msg)
        _payload = channel.dumps(msg)
        _send_t0 = time.time()  # [DISTRIBUTE_TIMING]
        for end in selected_ends:
            logger.debug(
                f"sending weights to {end} with model_version: {self._round} for task: {task_to_perform}"
            )
            if self.simulated:
                channel.set_end_property(end, PROP_SIM_SEND_TS, _sim_send_ts)
            channel.send_payload(end, _payload)
            self._record_task_dispatch(end, task_to_perform)
            # register round start time on each end for round duration
            # measurement.
            channel.set_end_property(
                end, PROP_ROUND_START_TIME, (self._round, datetime.now())
            )
            if telemetry.is_enabled() and self.link_runtime_uplink is not None:
                _le = self._link_extra(channel, end, self.link_runtime_uplink)
                if _le is not None:
                    ev, fields = build_dispatch(
                        round_num=self._round,
                        end_id=end,
                        task=task_to_perform,
                        time_mode=self.time_mode,
                        extra=_le,
                    )
                    telemetry.emit(ev, **fields)
        if selected_ends:
            logger.info(
                f"[DISTRIBUTE_TIMING] round={self._round} n_sends={len(selected_ends)} "
                f"send_wall_s={time.time() - _send_t0:.3f}"
            )

    def inform_end_of_training(self) -> None:
        """Inform all the trainers that the training is finished."""
        channel = self.cm.get_by_tag(self.dist_tag)
        if not channel:
            logger.debug(f"channel not found for tag {self.dist_tag}")
            return

        if telemetry.is_enabled():  # EV12 reads a starved sim's final vclock jump here
            telemetry.emit(EVENT_RUN_END, round=self._round, work_done=bool(self._work_done),
                           vclock_now=self.vclock_now)
        payload = {MessageType.EOT: self._work_done}
        # Sim trainers only advance _sim_now() on dispatch, so one that goes
        # quiet (withheld/evicted UN_AVL) never catches its avl_state up to
        # later trace transitions (UNAVAILABILITY_DESIGN.md's Batch 4 finding
        # 2). Piggyback the final vclock on this broadcast (reaches every
        # connected end regardless of dispatch state) as a last wake-up for
        # _refresh_avl_state() to flush queued transitions before exit.
        # Unconditional on `simulated`: the old `trainer_event_dict` gate left
        # non-avail-trace runs' final task_recv null for no reason.
        if self.simulated:
            payload[MessageType.SIM_SEND_TS] = self._avail_now()
        channel.broadcast(payload)
        logger.debug("done broadcasting end-of-training")

    def run_analysis(self):
        """Run analysis plugins and update results to metrics."""
        logger.debug("running analyzer plugins")

        plugins = self.plugin_manager.get_plugins(PluginType.ANALYZER)
        for plugin in plugins:
            # get callback function and call it
            func = plugin.callback()
            metrics = func(self.model, self.dataset)
            if not metrics:
                continue

            self.update_metrics(metrics)

    def save_metrics(self):
        """Save metrics in a model registry."""
        # update metrics with metrics from metric collector
        self.metrics = self.metrics | self.mc.get()
        self.mc.clear()
        logger.debug(f"saving metrics: {self.metrics}")
        if self.metrics:
            self.registry_client.save_metrics(self._round - 1, self.metrics)
            logger.debug("saving metrics done")
        self.metrics = dict()

    def _check_sim_wall_ceiling(self) -> None:
        """Sim failsafe (iii-b): stop once wall time exceeds sim_wall_ceiling_s (else
        max_wall_runtime_s, else 1x max_experiment_runtime_s). Round-independent,
        so a run that stops advancing rounds still hits it."""
        _max_rt = getattr(self.config.hyperparameters, "max_experiment_runtime_s", None)
        if not (self.simulated and _max_rt) or self._work_done:
            return
        _sim_wall_ceil = getattr(self.config.hyperparameters, "sim_wall_ceiling_s", None)
        _max_wall_rt = getattr(self.config.hyperparameters, "max_wall_runtime_s", None)
        _wall_elapsed = time.time() - getattr(self, "_run_start_wall_ts", self.agg_start_time_ts)
        if _sim_wall_ceil:
            _failsafe_s = float(_sim_wall_ceil)
        elif _max_wall_rt:
            _failsafe_s = float(_max_wall_rt)
        else:
            _failsafe_s = float(_max_rt)  # default: 1× virtual budget
        if _wall_elapsed > _failsafe_s:
            logger.warning(
                f"[SIM_WALL_CEILING] sim_wall_ceiling={_failsafe_s:.0f}s reached "
                f"(wall_elapsed={_wall_elapsed:.0f}s, "
                f"vclock={self._vclock.now:.0f}s, max_experiment_runtime_s={_max_rt}s) "
                f"at round {self._round}. "
                f"Sim is slower than real — investigate per-round parity (bug iii-c). "
                f"Stopping run."
            )
            self._work_done = True

    def increment_round(self):
        """Increment the round counter."""
        self._trainers_used_in_curr_round = []
        logger.debug(
            f"Incrementing current round: {self._round} and "
            f"cleared self._trainers_used_in_curr_round "
            f"{self._trainers_used_in_curr_round}"
        )
        # FX-D10: version counts committed aggregations (None = stack doesn't track it).
        if getattr(self, "_round_committed", None) is not False:
            self._round += 1
            self._work_done = self._round > self._rounds

        # Optional runtime cap: stop once max_experiment_runtime_s has elapsed.
        # Clock interpretation is mode-dependent:
        #   real mode  → wall-clock seconds (time.time() elapsed)
        #   sim mode   → virtual-clock seconds (vclock.now)
        # This lets one YAML value govern both modes: the same 1800s means
        # "30 wall-clock minutes" in real and "1800 virtual seconds" in sim.
        _max_rt = getattr(self.config.hyperparameters, "max_experiment_runtime_s", None)
        if _max_rt:
            if self.simulated and hasattr(self, "_vclock"):
                elapsed = float(self._vclock.now)
                clock_label = "sim"
            else:
                elapsed = time.time() - self.agg_start_time_ts
                clock_label = "wall"
            if elapsed >= float(_max_rt):
                logger.info(
                    f"max_experiment_runtime_s={_max_rt}s reached ({clock_label}_elapsed={elapsed:.0f}s) "
                    f"at round {self._round}; stopping run."
                )
                self._work_done = True
            self._check_sim_wall_ceiling()

        # Periodic virtual-clock progress log (sim mode only).
        # sim_rate = vclock/wall (virtual-seconds per wall-second; < 1 when sim is slow).
        # wall_speedup is computed post-hoc in compare_clock_parity.py as real_wall/sim_wall
        # for matched virtual time — that is the true "sim is faster/slower than real" measure.
        if self.simulated and hasattr(self, "_vclock"):
            _now = getattr(self, "_last_vclock_log_wall_ts", 0.0)
            if time.time() - _now >= 30.0:
                _wall_e = time.time() - self.agg_start_time_ts
                _v = float(self._vclock.now)
                _sim_rate = _v / _wall_e if _wall_e > 0 else 0.0
                _slow = " SLOWDOWN" if _sim_rate < 1.0 else ""
                logger.info(
                    f"[VCLOCK_PROGRESS] vclock={_v:.1f}s wall={_wall_e:.1f}s "
                    f"sim_rate={_sim_rate:.3f}{_slow} (virtual-s/wall-s) round={self._round}"
                )
                self._last_vclock_log_wall_ts = time.time()

        channel = self.cm.get_by_tag(self.dist_tag)
        if not channel:
            logger.debug(f"channel not found for tag {self.dist_tag}")
            return

        logger.debug(f"Incremented round to {self._round}")
        # set necessary properties to help channel decide how to
        # select ends
        channel.set_property("round", self._round)

    def save_params(self):
        """Save hyperparamets in a model registry."""
        if self.config.hyperparameters:
            self.registry_client.save_params(self.config.hyperparameters)

    def save_model(self):
        """Save model in a model registry."""
        if self.model:
            model_name = f"{self.config.job.name}-{self.config.job.job_id}"
            self.registry_client.save_model(model_name, self.model)

    def save_round_checkpoint(self):
        """Periodically checkpoint the global model for the offline oracle.

        Writes a plain ``state_dict`` (decoupled from the model class location)
        tagged with round + sim/wall time to ``<run>/checkpoints/`` (sibling of
        the ``telemetry/`` dir). The post-run ``oracle_misselection.py`` script
        recomputes each trainer's *true* current utility on its
        deterministically-unlocked data from these checkpoints, so we can
        measure mis-selection against the selector's stale belief.

        Self-contained (lazy config load) so it works identically whether the
        async stack overrides ``internal_init`` or not. Gated by the
        ``checkpoint`` hyperparameter and a no-op unless enabled. Telemetry-grade:
        must never break the training loop.
        """
        try:
            if not getattr(self, "_checkpoint_cfg_loaded", False):
                ckpt_cfg = (
                    getattr(self.config.hyperparameters, "checkpoint", None) or {}
                )
                self._checkpoint_enabled = (
                    str(ckpt_cfg.get("enabled", "False")) == "True"
                )
                self._checkpoint_every_n = int(
                    ckpt_cfg.get("every_n_rounds", 50) or 50
                )
                tdir = os.environ.get("FLAME_TELEMETRY_DIR")
                self._checkpoint_dir = (
                    os.path.join(os.path.dirname(tdir.rstrip("/")), "checkpoints")
                    if tdir
                    else None
                )
                self._checkpoint_cfg_loaded = True

            if not self._checkpoint_enabled or not self._checkpoint_dir:
                return
            if self.model is None or self.framework != MLFramework.PYTORCH:
                return
            if self._checkpoint_every_n > 1 and (
                self._round % self._checkpoint_every_n != 0
            ):
                return

            import torch

            # Aggregator sim-clock at this round: the virtual clock in simulated
            # mode (same clock that stamps trainers' sim_send_ts), else wall
            # elapsed. The oracle feeds this into _visible_sample_count.
            if self.simulated and hasattr(self, "_vclock"):
                sim_time_s = float(self._vclock.now)
            else:
                sim_time_s = float(time.time() - self.agg_start_time_ts)

            os.makedirs(self._checkpoint_dir, exist_ok=True)
            path = os.path.join(
                self._checkpoint_dir, f"round_{self._round:05d}.pt"
            )
            # Snapshot to CPU on the main thread (consistent), write off the
            # critical path in a daemon thread.
            blob = {
                "round": int(self._round),
                "sim_time_s": sim_time_s,
                "wall_ts": time.time(),
                "time_mode": self.time_mode,
                "state_dict": {k: v.detach().to("cpu", copy=True)
                               for k, v in self.model.state_dict().items()},
            }
            import threading

            def _write(p=path, b=blob):
                try:
                    torch.save(b, p + ".tmp")
                    os.replace(p + ".tmp", p)  # a killed writer never leaves a truncated .pt
                except Exception as e:
                    logger.warning(f"checkpoint write failed (non-fatal): {e}")
            # Non-daemon: exit waits for the write (a daemon killed inside torch.save aborts the process).
            threading.Thread(target=_write, daemon=False).start()
        except Exception as e:  # checkpointing must never break training
            logger.warning(f"save_round_checkpoint failed (non-fatal): {e}")

    def update_metrics(self, metrics: dict[str, float]):
        """Update metrics."""
        self.metrics = self.metrics | metrics
        # Telemetry: aggregator eval metrics (generic hook for all examples).
        if telemetry.is_enabled():
            ev, fields = build_agg_eval(round_num=self._round, metrics=metrics)
            telemetry.emit(ev, **fields)

    def _eval_stride(self) -> int:
        """Commits per eval -- the DETERMINISTIC eval cadence, identical in both
        modes. Read and logged once (§F-18). Duck-typed on config so test
        doubles can borrow this method or pin `_eval_every_n_commits` directly."""
        n = getattr(self, "_eval_every_n_commits", None)
        if n is None:
            hp = getattr(getattr(self, "config", None), "hyperparameters", None)
            n = max(1, int(getattr(hp, "eval_every_n_commits", 2) or 1))
            self._eval_every_n_commits = n
            logger.info(f"eval_every_n_commits = {n}")
        return n

    def _eval_snapshot_model(self):
        """Snapshot current weights into a reused eval model (main thread, cheap)
        so the full test-set forward pass can run OFF the aggregator's critical
        path. The synchronous eval was a per-round pause that penalised async
        baselines (more rounds -> more pauses). Returns the eval model, or None
        on a commit the stride skips.

        Call once per commit. WHICH commits evaluate is decided by the commit
        INDEX, never by whether the eval thread is free: gating on
        `_eval_inflight` made the cadence a wall-clock race sim lost
        structurally (it compresses the inter-commit gap; the test-set pass
        costs the same wall). Measured at 3600s -- real kept 99-100% of its
        evals, sim 49-60% on seven of nine baselines, so the two modes sampled
        the accuracy trajectory at different, host-speed-dependent points
        (§F-12) and `_check_target_stop` saw a subsampled series in sim.
        """
        self._eval_commit_seq = getattr(self, "_eval_commit_seq", 0) + 1
        # Explicit unbound call: test doubles borrow individual methods off this
        # class (same pattern as `_slot_holders` -> `_sim_slot_holder_set`).
        stride = TopAggregator._eval_stride(self)
        # Phase on the FIRST commit (1, 1+N, 1+2N ...), so stride 1 is exactly
        # "every commit" and both modes land on the same progress indices.
        if (self._eval_commit_seq - 1) % stride != 0:
            return None
        if getattr(self, "_eval_inflight", False):
            # Stride too small for this config. Wait it out and warn -- never
            # silently drop, which is the race this method exists to remove.
            logger.warning(
                f"eval still running at commit {self._eval_commit_seq}; "
                f"waiting (raise eval_every_n_commits above {stride} "
                f"for this baseline)"
            )
            done = getattr(self, "_eval_done", None)
            if done is not None and not done.wait(timeout=self._EVAL_WAIT_TIMEOUT_S):
                logger.warning("eval wait timed out; skipping this eval")
                return None
        try:
            import copy
            if getattr(self, "_eval_model", None) is None:  # on eval_device (FX-N77)
                self._eval_model = copy.deepcopy(self.model).to(getattr(self, "eval_device", None) or model_device(self.model))
            self._eval_model.load_state_dict(self.model.state_dict())
            self._eval_done = threading.Event()
            self._eval_inflight = True
            return self._eval_model
        except Exception as e:  # eval must never break training
            logger.warning(f"eval snapshot failed (non-fatal): {e}")
            self._eval_inflight = False
            return None

    def _eval_release(self) -> None:
        """Mark the in-flight eval finished. Must run in the eval thread's
        `finally`, so a failed eval can never wedge the cadence."""
        self._eval_inflight = False
        done = getattr(self, "_eval_done", None)
        if done is not None:
            done.set()

    def _eval_emit(self, round_num, test_loss, test_accuracy):
        """Emit agg_eval telemetry (tagged with the captured round) + wandb from
        the eval thread. telemetry.emit is lock-guarded, so this is thread-safe."""
        try:
            logger.info(
                f"[ASYNC_EVAL] round={round_num} test_loss={test_loss} "
                f"test_accuracy={test_accuracy}"
            )
            if telemetry.is_enabled():
                ev, fields = build_agg_eval(
                    round_num=round_num,
                    metrics={"test-loss": test_loss, "test-accuracy": test_accuracy},
                )
                telemetry.emit(ev, **fields)
            if hasattr(self, "loss_list"):
                self.loss_list.append(test_loss)
            if getattr(self, "log_to_wandb", False):
                try:
                    import wandb
                    wandb.log({"test_acc": test_accuracy, "test_loss": test_loss})
                except Exception:
                    pass
            self._check_target_stop(round_num, test_accuracy)
        finally:
            TopAggregator._eval_release(self)

    def _check_target_stop(self, round_num, test_accuracy):
        """Stop after `stable_evals_above_target` consecutive evals >= target.

        Called from the eval path (a daemon thread in the async stack, but only
        one eval is ever in flight, so the counter is touched by one thread at a
        time and the bool store is GIL-atomic). Resets on any dip so the stop
        reflects *sustained* accuracy, not a lucky spike.
        """
        target = getattr(self, "_target_accuracy", None)
        if target is None:
            return
        w = getattr(self, "_target_window", None)
        if w:  # FX-D229: windowed mean, robust to single-eval jitter
            self._target_evals = (getattr(self, "_target_evals", []) + [test_accuracy or 0.0])[-int(w):]
            if len(self._target_evals) == int(w) and sum(self._target_evals) / int(w) >= target:
                logger.info(f"[TARGET_STOP] round={round_num} mean of last {w} evals >= target={target}; stopping.")
                self._work_done = True
            return
        if test_accuracy is not None and test_accuracy >= target:
            self._consecutive_above_target += 1
        else:
            self._consecutive_above_target = 0
        if self._consecutive_above_target >= self._stable_evals_above_target:
            logger.info(
                f"[TARGET_STOP] round={round_num} test_accuracy={test_accuracy} "
                f">= target={target} for {self._consecutive_above_target} "
                f"consecutive evals; stopping."
            )
            self._work_done = True

    def _update_model(self):
        if self.framework == MLFramework.PYTORCH:
            self.model.load_state_dict(self.weights)
        elif self.framework == MLFramework.TENSORFLOW:
            self.model.set_weights(self.weights)

    def _update_weights(self):
        if self.framework == MLFramework.PYTORCH:
            self.weights = self.model.state_dict()
        elif self.framework == MLFramework.TENSORFLOW:
            self.weights = self.model.get_weights()

    def compose(self) -> None:
        """Compose role with tasklets."""

        with Composer() as composer:
            self.composer = composer

            task_internal_init = Tasklet("internal_init", self.internal_init)

            task_init = Tasklet("initialize", self.initialize)

            task_load_data = Tasklet("load_data", self.load_data)

            task_put = Tasklet("distribute", self.put, TAG_DISTRIBUTE)

            task_get_weights = Tasklet("aggregate", self.get, TAG_AGGREGATE)

            task_train = Tasklet("train", self.train)

            task_eval = Tasklet("evaluate", self.evaluate)

            task_analysis = Tasklet("analysis", self.run_analysis)

            task_save_metrics = Tasklet("save_metrics", self.save_metrics)

            task_increment_round = Tasklet("inc_round", self.increment_round)

            task_end_of_training = Tasklet(
                "inform_end_of_training", self.inform_end_of_training
            )

            task_save_params = Tasklet("save_params", self.save_params)

            task_save_model = Tasklet("save_model", self.save_model)

            task_checkpoint = Tasklet("checkpoint", self.save_round_checkpoint)

        # create a loop object with loop exit condition function
        loop = Loop(loop_check_fn=lambda: self._work_done)
        (
            task_internal_init
            >> task_load_data
            >> task_init
            >> loop(
                task_put
                >> task_get_weights
                >> task_train
                >> task_eval
                >> task_analysis
                >> task_save_metrics
                >> task_checkpoint
                >> task_increment_round
            )
            >> task_end_of_training
            >> task_save_params
            >> task_save_model
        )

    def run(self) -> None:
        """Run role."""
        self.composer.run()

    @classmethod
    def get_func_tags(cls) -> list[str]:
        """Return a list of function tags defined in the top level
        aggregator role."""
        return [TAG_DISTRIBUTE, TAG_AGGREGATE]
