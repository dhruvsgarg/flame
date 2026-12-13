# Copyright 2023 Cisco Systems, Inc. and its affiliates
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
"""Asynchronous horizontal FL top level aggregator."""

import itertools
import logging
import math
import time
from collections import deque
from datetime import datetime, timedelta

import numpy as np
from flame.channel import VAL_CH_STATE_RECV, VAL_CH_STATE_SEND, wait_arrival
from flame import harness
from flame.end import KEY_END_STATE, VAL_END_STATE_NONE, VAL_END_STATE_RECVD
from flame.common.constants import DeviceType
from flame.config import TrainerAvailState
from flame.common.util import (
    materialize_weights,
    model_device,
    pack_weights,
    weights_to_device,
    weights_to_model_device,
)
from flame.mode.composer import CloneComposer
from flame.mode.horizontal.nonfinite import hp_of as nonfinite_hp, nonfinite_reason, reject as nonfinite_reject
from flame.mode.horizontal.syncfl.top_aggregator import (
    TAG_AGGREGATE,
    TAG_DISTRIBUTE,
    _SIM_ORDER_SLACK_S,
)
from flame.mode.horizontal.syncfl.top_aggregator import TopAggregator as SyncTopAgg
from flame.mode.message import MessageType
from flame.mode.horizontal.client_duration import real_client_task_train_duration
from flame.mode.tasklet import Loop, Tasklet
from flame.optimizer.train_result import TrainResult
from flame import telemetry
from flame.telemetry.events import build_agg_round, build_dispatch, build_utility_belief
from flame.telemetry.agg_timing import agg_timing
from flame.sim import SimReorderBuffer
from flame.selector.properties import (PROP_AVL_STATE, PROP_LAST_PROBE_TS, PROP_LAST_REPORT_TS, PROP_LAST_REPORT_UPDATES,
                                       PROP_SIM_COMPLETION_TS, PROP_SIM_SEND_TS)
from flame.selector.oort import (
    PROP_DATASET_SIZE,
    PROP_LAST_SELECTED_ROUND,
    PROP_LAST_EVAL_ROUND,
    PROP_CLIENT_TASK_TRAIN_DURATION,
    PROP_ROUND_START_TIME,
    PROP_STAT_UTILITY,
    PROP_UPDATE_COUNT,
)

from flame.selector.properties import PROP_SATELLITE_INDEX

logger = logging.getLogger(__name__)

SEND_TIMEOUT_WAIT_S = 90  # 90 seconds timeout
# Real MQTT delivery overhead (agg→trainer + trainer→agg) expected in both real
# and sim (localhost). Added to budget_s before firing [TIMING_OVERRUN_AGG].
_NETWORK_SLACK_S = 2.0

# Max wall-clock to block on one async receive before skipping the cycle and
# re-selecting; guards against hanging when all in-flight trainers go quiet.
RECV_TIMEOUT_WAIT_S = 30

# Virtual-completion gate: each pass eagerly drains ready updates (grace-bounded
# recv_fifo also waits, capturing messages that reassemble during the pass) and
# then holds the commit while an in-flight trainer still stuck in the rxq is
# EXPECTED to complete earlier than the buffered minimum. Bounded by both the
# RECV_TIMEOUT_WAIT_S deadline and this pass cap so it never spins.
_SIM_GATE_MAX_PASSES = 64
# Gate slack: don't hold the commit for an in-flight trainer expected to complete
# only marginally earlier (absorbs budget-estimate noise). Defined in
# syncfl/top_aggregator.py; re-exported here since fwdllm_aggregator.py
# imports it from this module too.

# Poll cadence when an end's delay is unknown (drain_ready can't block on
# timeout=None); the outer per-pass loop, not this constant, does the waiting.
_SIM_GATE_POLL_TICK_S = 0.25


class TopAggregator(SyncTopAgg):
    """Asynchronous top level Aggregator implements an ML aggregation
    role."""

    # FX-D23: `send + D` lower-bounds sct, so a zero-slack gate is exact; fwdllm keeps _SIM_ORDER_SLACK_S.
    _SIM_ORDER_SLACK_DEFAULT_S = 0.0
    _CHECKIN_SYNC = False  # F42-T1: pool check-ins while slots are free
    _sim_order_slack_s = _SIM_ORDER_SLACK_DEFAULT_S

    def internal_init(self) -> None:
        """Initialize internal state for role."""
        logger.info("Calling internal init for SYNC from ASYNC")
        super().internal_init()

        self._agg_goal_cnt = 0
        self._agg_goal_weights = None
        self._agg_goal = self.config.hyperparameters.aggregation_goal or 1
        self._init_dynamic_kc()
        # An end may only contribute once per aggregation cycle (reset
        # alongside _agg_goal_cnt in _reset_agg_goal_variables). Guards
        # against a duplicate/late message from an end that was reclaimed
        # (selector SEND_TIMEOUT_WAIT_S) and reselected while its original
        # response was still in flight -- mirrors
        # fwdllm_aggregator._process_single_trainer_message's
        # _per_agg_trainer_list guard, which the generic asyncfl path
        # otherwise lacks. See examples/MIGRATING_TO_LAUNCHER.md's
        # aggregator gotchas (§2).
        self._agg_cycle_contributed_ends: set = set()
        # FX-D9: (end, model_version) of every committed train update; an update's identity.
        self._contributed_versions: set = set()
        # FX-D9: (end, task) -> [version, dispatch_ts, retries at that version] of its last dispatch.
        self._task_ledger: dict = {}
        self._last_rx_ts: dict = {}  # FX-L27: end -> `_avail_now` of its last received reply (real)
        # FX-N46: sim holds an ingested trainer's identity until the agg-goal cleanup, as real does.
        self._sim_identity_until_aggregate = str(
            getattr(self.config.hyperparameters, "sim_identity_until_aggregate", True)).lower() == "true"
        # FX-N54: with no recv end, a due withheld delivery is work to commit, not starvation.
        self._sim_reinject_when_idle = str(
            getattr(self.config.hyperparameters, "sim_reinject_when_idle", True)).lower() == "true"
        if str(getattr(self.config.hyperparameters, "unaware_ignores_trace", True)).lower() != "true":
            raise ValueError("R27: unaware_ignores_trace=False lets an unaware baseline select on the oracle trace")
        # FX-N56: an unaware baseline's withheld trainer keeps its slot until its 90s timeout, as in real.
        self._sim_hold_withheld_slot = str(
            getattr(self.config.hyperparameters, "sim_hold_withheld_slot", True)).lower() == "true"
        # FX-N60: an evicted/abandoned end's late update is ingested, as real receives it.
        self._sim_ingest_evicted = str(
            getattr(self.config.hyperparameters, "sim_ingest_evicted", True)).lower() == "true"
        # FX-N160: the commit gate waits for an evicted end's in-transit update due before the buffered min.
        self._sim_gate_evicted = str(
            getattr(self.config.hyperparameters, "sim_gate_evicted", True)).lower() == "true"
        # FX-D90: a send-gated trainer's held slot frees when its delivery commits, as in real.
        self._sim_hold_delivering_slot = str(
            getattr(self.config.hyperparameters, "sim_hold_delivering_slot", True)).lower() == "true"
        # FX-N157: a client committed before its sct (clock-jump clamp) stays busy until sct, as its device still computes.
        self._sim_busy_until_sct = str(getattr(self.config.hyperparameters, "sim_busy_until_sct", True)).lower() == "true"
        self._sim_busy_until: dict = {}
        # FX-D89: the abandon deadline is a sim clock event, as real's selector timer.
        self._sim_abandon_wakes = str(
            getattr(self.config.hyperparameters, "sim_abandon_wakes", True)).lower() == "true"
        # FX-D137: a commit-free return of _sim_recv_min keeps buffered ends' slots.
        self._sim_keep_slots_on_wake = str(
            getattr(self.config.hyperparameters, "sim_keep_slots_on_wake", True)).lower() == "true"
        # FX-D88: send-gated buffer heads are withheld before the gate, so it waits on earlier in-flight completions.
        self._sim_withhold_before_gate = str(
            getattr(self.config.hyperparameters, "sim_withhold_before_gate", True)).lower() == "true"
        # FX-D176: an eval's expected completion is its dispatch (evals span << D), so the gate waits for it.
        self._sim_eval_expect_at_send = str(
            getattr(self.config.hyperparameters, "sim_eval_expect_at_send", True)).lower() == "true"

        self._updates_in_queue = 0
        self._updates_recevied = {}
        self._trainer_participation_in_round_count = {}
        self._trainer_participation_in_round = {}
        self._per_round_update_list = []
        self._aggregator_staleness_track_rounds = []
        self._aggregator_round_avg_staleness = []
        self._per_trainer_staleness_track = {}
        self._track_trainer_version_duration_s = {}

        self._sim_buffer = SimReorderBuffer()
        self._sim_committed: set = set()
        self._sim_pending_commit: set = set()
        # C.2 send-time withhold: an in-flight update whose trainer is UN_AVL at
        # its completion (sct) is HELD here (end -> (sct, (msg, metadata))) and
        # re-injected into the buffer at its delivery_ts (commits stale). The
        # delivery_ts itself lives in the ClientAvailability pending_withheld ledger.
        self._sim_withheld_payload: dict = {}
        # end -> (orig_sct, delivery_ts) for an update currently re-injected into the
        # buffer awaiting its late (stale) commit. Lets the commit body recognize a
        # withheld delivery (vs a fresh/straggler commit) so it tags the "withheld"
        # past-dating bucket and emits the withheld_delivery rung with the true delay.
        self._sim_withheld_delivering: dict = {}
        self._sim_enqueue_round = {}  # end -> round it entered the reorder buffer
        # Virtual-completion gate: expected completion = dispatch vclock +
        # trainer's MODELED delay, so _sim_recv_min can't race past an update
        # that virtually completed but hasn't drained. Delay comes from
        # self._sim_known_delay_s; unseen trainers get no gate entry (see
        # _distribute_weights).
        self._sim_inflight_expected: dict = {}   # end -> expected sim_completion_ts

        # Past-dating source attribution: which seed produced each past-dated commit
        # (sct < vclock by > slack), so a pacing fix can target the dominant one. Sources:
        #   fresh      — dispatched <=1 round ago, lapped before its update landed
        #   redispatch — re-dispatched with a new sct already below the advanced clock
        #   straggler  — first commit, dispatched >1 round ago (genuinely slow in-flight)
        #   round1     — startup transient (current round <= 1)
        self._sim_pastdated_by_source: dict = {}  # source -> [count, gap_cum]
        self._sim_commit_count: dict = {}          # end -> times committed (re-dispatch tell)

        # post-commit re-dispatch gap: end -> vclock before which it stays out of selection
        # (last commit sct + sim_redispatch_gap_s). Models finish->re-dispatch latency, which
        # spaces completions but does NOT count toward staleness (set by the pre-commit hold).
        self._sim_cooldown_until: dict = {}
        _gap = getattr(self.config.hyperparameters, "sim_redispatch_gap_s", 0.0)
        self._sim_redispatch_gap_s: float = float(_gap) if _gap is not None else 0.0

        # Clock-jump clamp. The arrival gate above is inert in sim (real-GPU compute ~0.4s
        # wall, so every in-flight trainer is already buffered → gate_holds=0); a forced commit
        # of a far-future straggler then jumps vclock past the fresh fast cohort, past-dating
        # them. The clamp caps each commit's advance at the earliest MODELED completion of any
        # still-in-flight FUTURE (exp > vclock) trainer, so the clock creeps with that cohort.
        # Excludes exp <= vclock (due/abandoned) so a lost entry can't pin the clock.
        _clamp = getattr(self.config.hyperparameters, "sim_clock_jump_clamp", True)
        self._sim_clock_jump_clamp: bool = bool(_clamp) if _clamp is not None else True
        _slack = getattr(self.config.hyperparameters, "sim_order_slack_s", None)
        self._sim_order_slack_s = float(_slack) if _slack is not None else self._SIM_ORDER_SLACK_DEFAULT_S

        # Event-driven re-dispatch (async only; FALSIFIED, kept off — PARITY.md §3.evt).
        # Re-stamps each freed slot's refill at the vclock it FREED (not the shared round-start
        # frontier) to regain the per-trainer completion stagger the round boundary collapses.
        # Backdating bounded by one round's advance (~4s) << min compute (~12s), so no commit
        # past-dates at dispatch; MODEL_VERSION stays self._round. Default off ⇒ byte-identical.
        _stag = getattr(self.config.hyperparameters, "sim_staggered_redispatch", False)
        self._sim_staggered_redispatch: bool = bool(_stag) if _stag is not None else False

        # sct-ordered ingestion (async only; §3.drain). When on, _sim_recv_min fills the reorder
        # buffer by draining each in-flight end's rx queue directly (channel.drain_ready) instead
        # of via the recv_fifo streamer, whose background task + shared queue could strand a
        # delivered update out of the buffer's view and let the clock lap it (past-dating). A
        # COMPLETE buffer lets the min-sct gate commit in true completion order. Default off ⇒
        # recv_fifo path. Supersedes staggered re-dispatch, so the two aren't enabled together.
        _drain = getattr(self.config.hyperparameters, "sim_sct_ordered_drain", False)
        self._sim_sct_ordered_drain: bool = bool(_drain) if _drain is not None else False
        # Cold-start gate (FX-D4); default on (FX-D8).
        _csg = getattr(self.config.hyperparameters, "sim_cold_start_gate", True)
        self._sim_cold_start_gate: bool = True if _csg is None else bool(_csg)
        _cap = getattr(self.config.hyperparameters, "sim_gate_compute_cap_s", None)
        # FX-D50: unset = the task timeout.
        self._sim_gate_compute_cap_s: float = float(_cap) if _cap is not None else self._task_timeout_s()
        self._sim_dispatch_wall: dict = {}  # end -> wall time of its last sim dispatch
        # One-in-flight-per-trainer invariant (§3.resid, felix async). A trainer with an update
        # still outstanding must NOT be re-selected — real keeps it out of VAL_CH_STATE_SEND
        # until its update returns and is aggregated. Default off ⇒ unchanged selection.
        _resid = getattr(self.config.hyperparameters, "inflight_residence", False)
        self._inflight_residence: bool = bool(_resid) if _resid is not None else False
        # FIFO of vclocks at which a train-commit freed a slot; popped oldest-first to stamp
        # the trainer that refills that slot. Bounded (≈ concurrency in steady state; trimmed
        # so a transient imbalance can't make a stamp arbitrarily stale).
        self._sim_free_slot_ts: deque = deque(maxlen=128)
        self._sim_last_commit_sct: dict = {}  # end -> its last commit sct (held_s telem)

        # Real-mode settle sleep before selection (0 = compute-bound).
        _settle = getattr(self.config.hyperparameters, "real_distribute_settle_s", 0.1)
        self._real_distribute_settle_s: float = float(_settle) if _settle is not None else 0.1
        # FX-N18: real ingest via streamer-free drain_ready (default on; false ⇒ recv_fifo).
        self._real_drain_ready_ingest: bool = str(
            getattr(self.config.hyperparameters, "real_drain_ready_ingest", True)).lower() == "true"
        self._real_drain_pending: list = []  # (arrival ts, seq, (msg, metadata))
        self._real_recv_seq = 0

        self._prev_distribute_weights_success = False


        self.all_trainers = set()

    def _init_dynamic_kc(self) -> None:
        """FX-N109 I5: `selector.kwargs.dynamic_kc` {enabled, stats, policy, policy_kwargs, k_/c_ min/max}; absent = static K / c."""
        conf = (self.config.selector.kwargs or {}).get("dynamic_kc") or {}
        on = lambda k: str(conf.get(k, False)).lower() == "true"
        self._dkc, self._dkc_pending_k, self._dkc_updates = None, None, 0
        self._dkc_c_config = int((self.config.selector.kwargs or {}).get("c", 0) or 0)
        self._dkc_k_config = self._agg_goal
        self._dkc_stats, self._dkc_losses = None, []
        # F46 S4: loss phase for the server step (opt.phase_step) and / or the felix_c policy's c
        self._phase = None
        if getattr(self.optimizer, "phase_step", False) or conf.get("policy") == "felix_c":
            from flame.selector.loss_phase import LossPhase
            self._phase = LossPhase(window=int(conf.get("phase_window", 0) or 0) or self._n_trainers_hint())
        if on("enabled") or on("stats"):
            from flame.selector.update_stats import UpdateStats
            self._dkc_stats = UpdateStats()
        if on("enabled"):
            from flame.selector.dynamic_kc_controller import DynamicKCController
            from flame.selector.dynamic_kc_policy import build_policy
            self._dkc = DynamicKCController(
                build_policy(conf.get("policy", "noop"), conf.get("policy_kwargs") or {}),
                k_init=self._agg_goal, c_init=self._dkc_c_config or self._agg_goal,
                k_min=int(conf.get("k_min", 1)), k_max=int(conf.get("k_max", 100)),
                c_min=int(conf.get("c_min", 1)), c_max=int(conf.get("c_max", self._dkc_c_config or 100)),  # c <= config c: EV8
                k_follows_c=str(conf.get("k_follows_c", True)).lower() == "true")

    def _n_trainers_hint(self) -> int:
        """Population size for one sweep of updates: the configured trainer count, else the join minimum."""
        hp = self.config.hyperparameters
        return int(getattr(hp, "num_trainers", 0) or getattr(hp, "min_trainers_to_start", 0) or 100)

    def _dynamic_kc_step(self, channel) -> None:
        """FX-N109 I5: after a commit, close the cycle's update stats and ask the controller for the next K / c."""
        self._dkc_updates += self._agg_goal
        st = self._dkc_stats.close()
        ends = channel.all_ends() or []  # every joined end; channel.ends() would run a selection (F46 smoke)
        states = [channel.get_end_property(e, PROP_AVL_STATE) for e in ends]
        train_ok = {None, TrainerAvailState.AVL_TRAIN.value}  # no trace = every end trainable
        self._dkc_losses = getattr(self, "_dkc_losses", [])
        metrics = {"n_updates": self._dkc_updates, "model_version": self._round, "c_config": self._dkc_c_config,
                   "n_trainers": len(channel.all_ends() or []), "cycle_losses": self._dkc_losses,
                   "cycle_client_losses": getattr(self, "_dkc_client_losses", []),
                   "n_eligible_train": sum(s in train_ok for s in states), "noise_scale": st.get("noise_scale"),
                   "avg_staleness": float(np.mean(self._round_update_values["staleness"] or [0])),
                   "now": self._avail_now(), "val_probes": getattr(self, "_val_probes", []),
                   "val_reports": getattr(self, "_val_reports", []), "k_config": self._dkc_k_config,
                   "loss_phase": self._phase.phi if getattr(self, "_phase", None) is not None else None}
        k, c = self._agg_goal, self._dkc_c_config
        if self._dkc is not None:
            k, c = self._dkc.step(metrics)
            self._dkc_pending_k = k  # applied at the cycle reset: the inner loop exits on _agg_goal_cnt == _agg_goal
            channel.set_property("dynamic_c", c)
        if telemetry.is_enabled():
            from flame.selector.update_stats import cos_split
            telemetry.emit("dynamic_kc", round=self._round, k=k, c=c, step_scale=getattr(self.optimizer, "step_scale", None),
                           cos_stale_minus_fresh=cos_split(
                st.get("cos_by_staleness") or []),
                **{x: v for x, v in metrics.items()
                   if x not in ("model_version", "cycle_losses", "cycle_client_losses", "val_probes", "val_reports")},
                n_val_probes=len(metrics["val_probes"]), **(self._dkc.policy_state() if self._dkc is not None else {}),
                loss_per_sample=float(np.mean(self._dkc_losses)) if self._dkc_losses else None,
                **{x: st.get(x) for x in ("n", "g2", "tr_sigma", "sq_mean", "mean_sq")})
        self._dkc_losses, self._dkc_client_losses, self._val_probes, self._val_reports = [], [], [], []

    def _ingest_val_report(self, end, msg, src) -> None:
        """F42c / FX-N127 V2: pool a held-out report. (nll, correct, n) feeds pace_c; a V2 report (+ d_nll, d_correct, n_paired,
        prev version) feeds pace_gain with the updates and seconds between the two models it pairs (version -> (U, t) map)."""
        rep, v, now = msg[MessageType.VAL_PROBE], msg[MessageType.MODEL_VERSION], self._avail_now()
        self._val_probes = getattr(self, "_val_probes", [])
        self._val_probes.append((now, *rep[:3]))
        e = dict(t=now, src=src, nll=rep[0], correct=rep[1], n=rep[2])
        if len(rep) >= 7 and rep[5] > 0:
            vu = getattr(self, "_version_updates", {})
            (u1, t1), (u0, t0) = vu.get(v, (0, 0.0)), vu.get(rep[6], (0, 0.0))
            e.update(d_nll=rep[3], d_correct=rep[4], n_pair=rep[5], du=u1 - u0, dt=t1 - t0)
        self._val_reports = getattr(self, "_val_reports", [])
        self._val_reports.append(e)
        if telemetry.is_enabled():
            telemetry.emit("val_probe", round=self._round, end_id=end, model_version=v, loss=rep[0] / max(rep[2], 1),
                           acc=rep[1] / max(rep[2], 1), n=rep[2], vclock_now=now, src=src,
                           **{k: e[k] for k in ("d_nll", "d_correct", "n_pair", "du", "dt") if k in e})

    def _reset_agg_goal_variables(self):
        logger.debug("##### reset agg goal variables")
        # A starvation/budget exit before K is not a committed model version.
        self._round_committed = False
        # reset agg goal count
        self._agg_goal_cnt = 0
        if getattr(self, "_dkc_pending_k", None) is not None:  # bare-init guard (tests)
            self._agg_goal, self._dkc_pending_k = self._dkc_pending_k, None

        # reset the per-cycle duplicate-contribution guard (see internal_init)
        self._agg_cycle_contributed_ends = set()

        # reset agg goal weights
        self._agg_goal_weights = None
        logger.debug(
            f"##### reset _agg_goal_cnt:{self._agg_goal_cnt}, _agg_goal_weights: "
            f"{self._agg_goal_weights}"
        )

        if self.simulated:
            self._sim_committed.clear()


    @staticmethod
    def _sim_end_has_ready_msg(channel, end) -> bool:
        """True if `end`'s rx queue holds a message (non-blocking readiness check).

        Used by _sim_recv_min to drain a physically-arrived in-flight update
        regardless of its modeled completion time, so slow trainers are buffered as
        futures rather than drained-in late and committed past-dated."""
        try:
            e = channel._ends.get(end)
            return e is not None and not e.is_rxq_empty()
        except Exception:
            return False

    # C.2 / C.3 commit-loop wiring (_sim_pop_committable, _sim_reinject_ready_withheld,
    # _abandon_stalled) is shared, library-level in ClientAvailability so the oort
    # stack rides the identical logic. The asyncfl gate tracker (_sim_inflight_expected)
    # is reached via the mixin's guarded _avail_drop_inflight hook.

    def _sim_cold_start_inflight(self) -> set:
        """First-contact ends (no known delay) dispatched within the compute cap and not yet
        buffered or committed -- invisible to _sim_inflight_expected. Empty when the flag is off."""
        if not getattr(self, "_sim_cold_start_gate", False):
            return set()
        cap = getattr(self, "_sim_gate_compute_cap_s", 10.0)
        now = time.time()
        return {
            e for e, w in getattr(self, "_sim_dispatch_wall", {}).items()
            if e not in self._sim_known_delay_s and now - w <= cap
            and not self._sim_buffer.has(e) and e not in self._sim_committed
        }

    def _sim_cold_start_busy(self) -> set:
        """First-contact ends dispatched and not yet buffered/committed/freed. Uncapped: busy
        (slot identity) lasts until commit; the wall cap only bounds the commit-order wait."""
        if not getattr(self, "_sim_cold_start_gate", False):
            return set()
        return {
            e for e in getattr(self, "_sim_dispatch_wall", {})
            if e not in self._sim_known_delay_s
            and not self._sim_buffer.has(e) and e not in self._sim_committed
        }

    def _sim_ingest_evicted_updates(self, channel) -> None:
        """FX-N60: buffer an evicted/abandoned end's arrived update; no probe set covers it."""
        if not getattr(self, "_sim_ingest_evicted", False) or not getattr(self, "pending_withheld", None):
            return
        waiting = [e for e in self.pending_withheld
                   if e not in getattr(self, "_sim_withheld_payload", {}) and not self._sim_buffer.has(e) and channel.has(e)]
        if not waiting:
            return
        for msg, metadata in channel.drain_ready(waiting, timeout=None):
            if not msg:
                continue
            prepared = self._prepare_simulated_update(channel, metadata[0], msg, metadata)
            if prepared is None:
                self._avail_drop_inflight(metadata[0])
                self.commit_withheld(metadata[0])
                continue
            msg, metadata = prepared
            sct = msg.get(MessageType.SIM_COMPLETION_TS)
            self._sim_buffer.add(metadata[0], float(sct if sct is not None else self._vclock.now), (msg, metadata))
            logger.info(f"[EVICTED_INGEST] end={str(metadata[0])[-4:]} sct={sct}")

    def _sim_evicted_in_transit(self, channel) -> dict:
        """FX-N160: evicted ends whose update has not arrived -> its earliest delivery (pending_withheld lower bound)."""
        if not getattr(self, "_sim_gate_evicted", False) or not getattr(self, "pending_withheld", None):
            return {}
        pay, gave_up = getattr(self, "_sim_withheld_payload", {}), self.__dict__.setdefault("_sim_evicted_gave_up", set())
        return {e: float(d) for e, d in self.pending_withheld.items()
                if math.isfinite(d) and e not in pay and (e, d) not in gave_up and not self._sim_buffer.has(e) and channel.has(e)}

    def _sim_unknown_stuck(self, pending_ends) -> bool:
        """Cold-start gate: hold while a pending first-contact end may still be computing."""
        stuck = bool(self._sim_cold_start_inflight() & set(pending_ends))
        if stuck:
            self._sim_cold_start_holds = getattr(self, "_sim_cold_start_holds", 0) + 1
        return stuck

    def _sim_recv_min(self, channel, recv_ends):
        """Barrier: drain the in-flight set, then commit the smallest
        sim_completion_ts. The virtual clock advances TO each committed completion
        (vclock = max(vclock, sct) in _advance_sim_clock); with
        sim_commit_overhead_s = 0 the clock therefore tracks completions rather
        than a per-commit overhead ramp. The overhead-on-clock was the root
        cause: it ran the clock ahead of completions (overhead_cum dominated the
        clock), inflating and drifting staleness. Periodic [SIM_CLOCK_DIAG]
        verifies the clock is now sct-driven."""
        if not hasattr(self, "_sim_inflight_expected"):  # bare-init guard (tests)
            self._sim_inflight_expected = {}
            self._sim_withheld_payload = {}
            self._sim_withheld_delivering = {}
            self._sim_pastdated_by_source = {}
            self._sim_commit_count = {}
        if not hasattr(self, "_sim_known_delay_s"):  # bare-init guard (tests)
            self._sim_known_delay_s = {}
        barrier_t0 = time.time()
        # FX-D50: no update is lost before its task timeout.
        _ttl = self._task_timeout_s() if hasattr(self, "_task_timeout_s") else RECV_TIMEOUT_WAIT_S
        deadline = barrier_t0 + max(RECV_TIMEOUT_WAIT_S, _ttl)
        drained_all = True
        probed = 0
        # Eager drain + virtual-completion gate: each pass pulls every ready update
        # into the buffer (grace-bounded recv_fifo also WAITS, capturing messages
        # that reassemble during the pass). Then the gate holds the commit while an
        # in-flight trainer whose update is still stuck in the rxq is EXPECTED to
        # complete earlier than the buffered minimum — so the clock can't race past
        # a virtually-completed-but-undelivered update (the straggler source).
        def _ingest(msg, metadata):
            # Buffer one received update into the sct-ordered reorder buffer,
            # keyed by its actual sender + sct.
            actual_end = metadata[0]
            prepared = self._prepare_simulated_update(channel, actual_end, msg, metadata)
            if prepared is None:
                self._avail_drop_inflight(actual_end)
                return
            msg, metadata = prepared
            self._note_sim_known_delay(actual_end, msg)
            sct = msg.get(MessageType.SIM_COMPLETION_TS)
            if sct is None:
                sct = self._vclock.now
            # Tripwire (#3): a trainer should be in-flight (hence buffered)
            # at most once; re-adding overwrites a prior update of its.
            if self._sim_buffer.has(actual_end):
                self._sim_dupadd = getattr(self, "_sim_dupadd", 0) + 1
            self._sim_buffer.add(actual_end, float(sct), (msg, metadata))
            if actual_end in self._sim_inflight_expected:  # FX-D23: arrived → exact sct, not the leg-free lower bound
                self._sim_inflight_expected[actual_end] = float(sct)
            if not hasattr(self, "_sim_enqueue_round"):
                self._sim_enqueue_round = {}
            self._sim_enqueue_round.setdefault(actual_end, getattr(self, "_round", 0))

        for _pass in itertools.count():  # FX-D50: bounded by `deadline`
            # Ingest arrived in-flight updates into the sct-ordered buffer. The
            # probe set is the recv_ends snapshot (taken once upstream in
            # _aggregate_weights) UNION the LIVE in-flight set — a stale snapshot
            # alone misses ends that entered RECV after it, which is what let the
            # gate spin on an earliest-expected straggler it never probed and then
            # commit past it (past-dated, staleness drift).
            live_inflight = [
                e for e in set(recv_ends) | set(self._sim_inflight_expected)
                | self._sim_cold_start_inflight()
                if channel.has(e)
                and not self._sim_buffer.has(e) and e not in self._sim_committed
            ]
            _evicted = self._sim_evicted_in_transit(channel)
            live_inflight += [e for e in _evicted if e not in live_inflight]
            # ends still pending ingestion this pass — drives the "nothing left to
            # commit and nothing in flight" loop-exit below (per ingestion path).
            _pending_ends = live_inflight
            # Derive gate safety from current in-memory state, before this
            # pass's ingest call (mirrors `earlier_stuck` below, computed
            # early). Still probes rather than skipping outright, so only the
            # BLOCKING wait shrinks -- full per-trainer delay bound down to
            # one scheduling window.
            _pre_bmin = self._sim_buffer.peek_min_ts()
            _pre_inflight = [
                (e, exp) for e, exp in self._sim_inflight_expected.items()
                if not self._sim_buffer.has(e) and e not in self._sim_committed
            ] + list(_evicted.items())
            if getattr(self, "_sim_sct_ordered_drain", False):
                # sct-faithful ingestion: drain each live in-flight end's rx queue
                # DIRECTLY (no recv_fifo streamer), so the buffer is a COMPLETE
                # snapshot of every arrived in-flight update — the streamer could
                # strand a delivered update out of the buffer's view and let the
                # clock lap it (commit past-dated). Already-buffered/committed ends
                # are excluded above, so a HOLD pass waits (drain_ready's poll)
                # only on the genuinely-not-yet-arrived earlier-sct straggler.
                if live_inflight:
                    probed = max(probed, len(live_inflight))
                    # Exact bound when known; else a poll tick (drain_ready
                    # can't block on timeout=None) -- the outer pass loop retries.
                    _timeout = self._sim_recv_timeout_s(live_inflight)
                    _fast_safe = _timeout is not None and self._sim_gate_is_safe(
                        _pre_bmin, _pre_inflight
                    )
                    _probe_timeout = (
                        self._SIM_GATE_FAST_PROBE_TIMEOUT_S if _fast_safe
                        else (_timeout if _timeout is not None else self._SIM_RECV_MARGIN_S)
                    )
                    for msg, metadata in channel.drain_ready(
                        live_inflight,
                        timeout=_probe_timeout,
                    ):
                        _ingest(msg, metadata)
                    drained_all = all(
                        self._sim_buffer.has(e) or e in self._sim_committed
                        for e in live_inflight
                    )
            else:
                # Legacy recv_fifo ingestion (default). An in-flight end is probed
                # if it is physically READY (non-empty rxq) — drain it regardless of
                # `exp` so a slow trainer whose message already arrived buffers as a
                # FUTURE instead of being drained-in late and committed past-dated —
                # OR its modeled `exp` is at/before the buffered minimum (+slack), so
                # the gate can still wait for an expected-soon straggler whose
                # fragments are mid-reassembly.
                _bmin = self._sim_buffer.peek_min_ts()
                _probe_ceiling = (
                    _bmin + self._sim_order_slack_s if _bmin is not None else float("inf")
                )
                to_probe = [e for e in recv_ends
                            if not self._sim_buffer.has(e) and e not in self._sim_committed]
                _seen = set(to_probe)
                to_probe += [
                    e for e, exp in self._sim_inflight_expected.items()
                    if e not in _seen and channel.has(e)
                    and not self._sim_buffer.has(e) and e not in self._sim_committed
                    and (self._sim_end_has_ready_msg(channel, e) or exp <= _probe_ceiling)
                ]
                to_probe += [e for e in self._sim_cold_start_inflight()
                             if e not in _seen and e not in to_probe and channel.has(e)]
                to_probe += [e for e in _evicted if e not in to_probe]
                _pending_ends = to_probe
                if to_probe:
                    probed = max(probed, len(to_probe))
                    # Exact bound when known; None to genuinely block.
                    _timeout = self._sim_recv_timeout_s(to_probe)
                    _fast_safe = _timeout is not None and self._sim_gate_is_safe(
                        _pre_bmin, _pre_inflight
                    )
                    _probe_timeout = (
                        self._SIM_GATE_FAST_PROBE_TIMEOUT_S if _fast_safe else _timeout
                    )
                    for msg, metadata in channel.recv_fifo(
                        to_probe, first_k=len(to_probe), timeout=_probe_timeout
                    ):
                        if msg is None:  # no more ready (bound expired or set drained)
                            break
                        _ingest(msg, metadata)
                    drained_all = all(self._sim_buffer.has(e) for e in to_probe)
            # Gate: earliest expected completion among un-drained in-flight trainers.
            if getattr(self, "_sim_withhold_before_gate", True) and getattr(self, "trainer_event_dict", None) is not None:
                self._sim_withhold_gated_heads(channel)
            buffered_min = self._sim_buffer.peek_min_ts()
            _stuck_end, min_stuck = None, None
            for e, exp in self._sim_inflight_expected.items():
                if self._sim_buffer.has(e) or e in self._sim_committed:
                    continue  # already drained into the buffer, or committed
                if min_stuck is None or exp < min_stuck:
                    min_stuck, _stuck_end = exp, e
            _evicted = self._sim_evicted_in_transit(channel)
            for e, exp in _evicted.items():
                if min_stuck is None or exp < min_stuck:
                    min_stuck, _stuck_end = exp, e
            earlier_stuck = (buffered_min is not None and min_stuck is not None
                             and min_stuck + self._sim_order_slack_s < buffered_min)
            unknown_stuck = self._sim_unknown_stuck(_pending_ends)
            if buffered_min is None and not _pending_ends:
                break  # nothing to commit and nothing in flight
            if not earlier_stuck and not unknown_stuck:
                break  # the buffered minimum is the true next completion
            if time.time() >= deadline:
                # A stuck trainer never arrived within the failsafe; stop waiting
                # for it (treat as lost so it can't block future commits too) and
                # commit the buffered min.
                self._sim_gate_failsafe = getattr(self, "_sim_gate_failsafe", 0) + 1
                logger.warning(f"[SIM_GATE_FAILSAFE] round={getattr(self, '_round', -1)} dropping "
                               f"{str(_stuck_end)[-4:]} exp={min_stuck} after {time.time() - barrier_t0:.0f}s wall")
                if _stuck_end is not None:
                    self._sim_inflight_expected.pop(_stuck_end, None)
                    if _stuck_end in _evicted:
                        self.__dict__.setdefault("_sim_evicted_gave_up", set()).add((_stuck_end, _evicted[_stuck_end]))
                break
            # else: HOLD — an in-flight trainer is expected to complete before the
            # buffered min, so committing now would lap it (the past-dating source).
            # Loop to keep draining/waiting for that earlier-expected stuck trainer.
            self._sim_gate_holds = getattr(self, "_sim_gate_holds", 0) + 1
        barrier_wait = time.time() - barrier_t0

        _abandon_ts = self._next_abandon_ts(channel) if getattr(self, "_sim_abandon_wakes", True) else None
        if _abandon_ts is not None:  # FX-D89: abandon on time, so distribute replaces the end then
            # any earlier event wins: a buffered completion, a withheld delivery, an in-flight update still in transit
            _bmin = self._sim_buffer.peek_min_ts()
            _transit = [t for e, t in self._sim_inflight_expected.items()
                        if not self._sim_buffer.has(e) and e not in self._sim_committed]
            _next_ts = min(list(getattr(self, "pending_withheld", {}).values()) + _transit
                           + ([_bmin] if _bmin is not None else []), default=math.inf)
            _budget = float(getattr(self.config.hyperparameters, "max_experiment_runtime_s", None) or math.inf)
            if _abandon_ts < min(_next_ts, _budget) and not self._sim_cold_start_inflight():
                self._vclock.advance(_abandon_ts + 1e-6)
                logger.info(f"[ABANDON_WAKE] vclock->{self._vclock.now:.1f} next={_next_ts:.1f}")
                if getattr(self, "_sim_keep_slots_on_wake", True):
                    self._sim_keep_buffered_slots(channel)
                return None, ("", datetime.now())
        # Pop the minimum regardless of recv_ends membership so buffered updates
        # are not lost when an end is cleaned up before its commit. First re-inject
        # any withheld update whose delivery_ts has arrived (C.2), then pop the
        # smallest update that is actually committable — an in-flight trainer that is
        # UN_AVL at its completion (sct) is send-gated: held now, delivered stale at
        # delivery_ts. Gate off ⇒ both are no-ops / a single pop (byte-identical).
        self._sim_reinject_ready_withheld()
        popped = self._sim_pop_committable(channel)
        if popped is None:
            if getattr(self, "_sim_keep_slots_on_wake", True):
                self._sim_keep_buffered_slots(channel)
            return None, ("", datetime.now())
        _end, sct, (m, md) = popped
        # Clamp the clock-jump to the earliest in-flight FUTURE modeled completion
        # so a far-future straggler commit can't lap the fresh fast cohort. Only
        # exp > vclock counts (an already-due/abandoned end never pins the clock);
        # never advance backwards. Committing a straggler "early" (vclock < sct) is
        # the intended in-flight residence, not a past-dating.
        _advance_to = sct
        if getattr(self, "_sim_clock_jump_clamp", True):
            _now = self._vclock.now
            _min_future_exp = None
            for e, exp in self._sim_inflight_expected.items():
                if e == _end or e in self._sim_committed:
                    continue
                if exp > _now and (_min_future_exp is None or exp < _min_future_exp):
                    _min_future_exp = exp
            if _min_future_exp is not None:
                _advance_to = max(_now, min(sct, _min_future_exp + self._sim_order_slack_s))
        self._advance_sim_clock(_advance_to)
        if sct > self._vclock.now and getattr(self, "_sim_busy_until_sct", True):  # FX-N157
            self.__dict__.setdefault("_sim_busy_until", {})[_end] = sct
        # Re-dispatch tell (second contribution this cycle). Drives the past-dating source breakdown.
        _was_recommit = _end in getattr(self, "_agg_cycle_contributed_ends", ())
        if not hasattr(self, "_sim_commit_count"):
            self._sim_commit_count = {}
        self._sim_commit_count[_end] = self._sim_commit_count.get(_end, 0) + 1
        self._sim_committed.add(_end)
        # C.2 withheld delivery: this commit is the late (stale) delivery of an
        # update that was send-gated while its trainer was UN_AVL. Tag it so the
        # past-dating attribution uses the "withheld" bucket (intended staleness,
        # not a pacing bug) and emit the withheld_delivery rung with the true
        # down-window delay (delivery_ts − original sct) and resulting staleness.
        # Async (fedbuff weighting) accept-stale ⇒ accepted=True; sync feddance
        # reject-over-tolerance is wired in Stage E.
        _withheld_meta = self._sim_take_withheld_delivering(_end)
        _is_withheld = _withheld_meta is not None
        if _is_withheld:
            self._emit_withheld_delivery(_end, m, _withheld_meta[0], _withheld_meta[1])
        # start this end's post-commit re-dispatch cooldown. Held out of
        # selection (in _distribute_weights) until vclock >= sct + gap, so it
        # returns with a fresher model_version -- the gap spaces completions
        # without counting toward this update's (already-recorded) staleness.
        _gap = getattr(self, "_sim_redispatch_gap_s", 0.0)
        if _gap > 0.0:
            if not hasattr(self, "_sim_cooldown_until"):
                self._sim_cooldown_until = {}
            self._sim_cooldown_until[_end] = sct + _gap
        # Event-driven re-dispatch bookkeeping: record this commit's sct (held_s
        # telemetry) and, for a TRAIN commit, push the just-advanced vclock as the
        # freed-slot stamp. The trainer that refills this slot rides this vclock
        # (popped FIFO in _distribute_weights) instead of the round-start frontier,
        # so train dispatches ≈ train commits keep the FIFO balanced and fresh.
        if not hasattr(self, "_sim_last_commit_sct"):
            self._sim_last_commit_sct = {}
        self._sim_last_commit_sct[_end] = sct
        if getattr(self, "_sim_staggered_redispatch", False):
            _is_train = isinstance(m, dict) and (
                MessageType.WEIGHTS in m or MessageType.WEIGHTS_BYTES in m
            )
            if _is_train:
                if not hasattr(self, "_sim_free_slot_ts"):
                    self._sim_free_slot_ts = deque(maxlen=128)
                self._sim_free_slot_ts.append(self._vclock.now)
        # Gate bookkeeping: trainer no longer in flight; its MODELED_DELAY_S
        # was already learned into _sim_known_delay_s by _ingest above.
        if self._sim_inflight_expected.get(_end, float(sct)) == float(sct):  # FX-N157: keep a newer dispatch's entry
            self._sim_inflight_expected.pop(_end, None)
            getattr(self, "_sim_dispatch_wall", {}).pop(_end, None)
        _commit_gap = self._vclock.now - sct
        # a "past-dated" commit is one the clock already lapped
        # (sct < vclock by more than the gate slack) — exactly what inflates
        # version-vs-clock and drifts staleness. The predictor fix should drive
        # this count and the cumulative past-dating toward zero.
        if _commit_gap > self._sim_order_slack_s:
            self._sim_pastdated_commits = getattr(self, "_sim_pastdated_commits", 0) + 1
            self._sim_pastdated_gap_cum = getattr(self, "_sim_pastdated_gap_cum", 0.0) + _commit_gap
            self._sim_pastdated_gap_max = max(getattr(self, "_sim_pastdated_gap_max", 0.0), _commit_gap)
            # Attribute the past-dating to its seed so the pacing fix can target the
            # dominant one (see _sim_pastdated_by_source init). round_lag = how many
            # rounds ago this update was trained (current round - its MODEL_VERSION).
            _mv = m.get(MessageType.MODEL_VERSION) if isinstance(m, dict) else None
            _round_lag = (self._round - int(_mv)) if _mv is not None else None
            if _is_withheld:
                _src = "withheld"  # intended late stale delivery, not a pacing bug
            elif self._round <= 1:
                _src = "round1"
            elif _was_recommit:
                _src = "redispatch"
            elif _round_lag is not None and _round_lag <= 1:
                _src = "fresh"
            else:
                _src = "straggler"
            if not hasattr(self, "_sim_pastdated_by_source"):
                self._sim_pastdated_by_source = {}
            _agg = self._sim_pastdated_by_source.setdefault(_src, [0, 0.0])
            _agg[0] += 1
            _agg[1] += _commit_gap
        logger.info(  # [SIM_BARRIER]: barrier_wait_s should track wall_lag
            f"[SIM_BARRIER] round={getattr(self, '_round', -1)} end={_end[-4:]} "
            f"barrier_wait_s={barrier_wait:.3f} probed={probed} "
            f"buf_depth={len(self._sim_buffer)} sct={sct:.1f} "
            f"T_v={self._vclock.now:.1f} commit_gap_s={_commit_gap:.1f}"
        )
        # ── clock / completion-spacing diagnostics ──────────
        # With overhead=0 the clock should be sct-driven: overhead_cum ~ 0 and
        # sct_adv_cum ~ vclock. buf_past (sct<=vclock, already completed) vs
        # buf_future (sct>vclock, not yet completed but physically arrived early):
        # a buffer full of FUTURE completions, committed early, is the remaining
        # throughput/dispatch-spacing question (advance ~3.0 vs real 4.5).
        self._sim_diag_n = getattr(self, "_sim_diag_n", 0) + 1
        if self._sim_diag_n % 500 == 0:
            _now = self._vclock.now
            _scts = [ts for ts, _ in self._sim_buffer._items.values()]
            _past = sum(1 for s in _scts if s <= _now)
            _bmin = self._sim_buffer.peek_min_ts()
            _lead = (_now - _bmin) if _bmin is not None else 0.0
            _pd_src = " ".join(
                f"{k}={v[0]}/{v[1]:.0f}s"
                for k, v in sorted(getattr(self, "_sim_pastdated_by_source", {}).items())
            ) or "none"
            logger.info(
                f"[SIM_CLOCK_DIAG] commits={self._sim_diag_n} "
                f"round={getattr(self, '_round', -1)} vclock={_now:.0f} "
                f"overhead_cum={getattr(self, '_sim_overhead_cum', 0.0):.0f} "
                f"sct_adv_cum={getattr(self, '_sim_sct_adv_cum', 0.0):.0f} "
                f"vclock_lead_over_buf={_lead:.1f} buf_depth={len(_scts)} "
                f"buf_past={_past} buf_future={len(_scts) - _past} "
                f"commit_gap_s={_commit_gap:.1f} barrier_wait_s={barrier_wait:.2f} "
                f"inflight_tracked={len(self._sim_inflight_expected)} "
                f"gate_holds={getattr(self, '_sim_gate_holds', 0)} "
                f"gate_failsafe={getattr(self, '_sim_gate_failsafe', 0)} "
                f"cold_start_holds={getattr(self, '_sim_cold_start_holds', 0)} "
                f"pastdated_commits={getattr(self, '_sim_pastdated_commits', 0)} "
                f"pastdated_gap_cum={getattr(self, '_sim_pastdated_gap_cum', 0.0):.0f} "
                f"pastdated_gap_max={getattr(self, '_sim_pastdated_gap_max', 0.0):.0f} "
                f"pastdated_by_source=[{_pd_src}] "
                f"known_delay_n={len(self._sim_known_delay_s)} "
                f"dup_buffer_adds={getattr(self, '_sim_dupadd', 0)}"
            )
        self._sim_keep_buffered_slots(channel)
        # FX-D12: a buffered end was reset to NONE; committed, it must leave RECV.
        if channel.has(_end):
            channel._ends[_end].set_property(KEY_END_STATE, VAL_END_STATE_RECVD)
        # Release trainer that was blocked waiting for this cross-round commit.
        # Free its concurrency slot too (selected_ends), now that it committed,
        # so the next selection can refill it — the slot was held since round end.
        if _end in self._sim_pending_commit:
            self._sim_pending_commit.discard(_end)
            sel = channel._selector
            # FX-N46: like real, ingest frees the slot; identity (all_selected) waits for the agg-goal cleanup.
            if not getattr(self, "_sim_identity_until_aggregate", True) and _end in sel.all_selected:
                del sel.all_selected[_end]
            if sel.requester in sel.selected_ends:
                sel.selected_ends[sel.requester].discard(_end)
            if channel.has(_end) and not getattr(self, "_sim_identity_until_aggregate", True):
                channel._ends[_end].set_property(KEY_END_STATE, VAL_END_STATE_NONE)
            logger.info(f"[SIM_PENDING_COMMIT] released {_end[-4:]} sct={sct:.1f}")
        return m, md

    def _sim_keep_buffered_slots(self, channel) -> None:
        """A buffered end is still in flight: NONE, not RECVD, so FX-D24 keeps its slot until commit (FX-D137)."""
        for _buf_end in self._sim_buffer.pending_ends():
            if channel.has(_buf_end):
                channel._ends[_buf_end].set_property(KEY_END_STATE, VAL_END_STATE_NONE)

    def _real_drain_recv(self, channel, recv_ends):
        """FX-N18: streamer-free twin of ``next(recv_fifo(recv_ends, 1))``; pops the
        earliest-arrival update from a persistent drain_ready buffer."""
        pending = self._real_drain_pending
        deadline = min(time.time() + RECV_TIMEOUT_WAIT_S, self._real_budget_end_wall())
        _reclaim = self._next_reclaim_wall(channel)
        if _reclaim is not None:  # FX-D50: wake at the selector's reclaim
            deadline = min(deadline, max(time.time(), _reclaim) + 0.01)

        def _buffer(drained):
            for msg, md in drained:
                if not msg:  # leave notification
                    continue
                self._real_recv_seq += 1
                pending.append((md[1], self._real_recv_seq, (msg, md)))

        _buffer(channel.drain_ready(recv_ends, timeout=0))
        while not pending and recv_ends:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            _buffer(channel.drain_ready(recv_ends, timeout=remaining))
        if not pending:
            return None, ("", datetime.now())
        pending.sort(key=lambda x: (x[0] is None, x[0] or 0, x[1]))
        _, _, (msg, md) = pending.pop(0)
        if channel.has(md[0]):  # FX-D12: a buffered end was reset to NONE
            channel._ends[md[0]].set_property(KEY_END_STATE, VAL_END_STATE_RECVD)
        # L4: drain_ready marked every pulled end RECVD; a still-buffered one keeps its slot.
        for _, _, (_, (_e, _)) in pending:
            if channel.has(_e):
                channel._ends[_e].set_property(KEY_END_STATE, VAL_END_STATE_NONE)
        return msg, md

    def _real_budget_end_wall(self) -> float:
        """Real: wall ts at which max_experiment_runtime_s runs out (inf if unset)."""
        hp = getattr(getattr(self, "config", None), "hyperparameters", None)
        max_rt, start = getattr(hp, "max_experiment_runtime_s", None), getattr(self, "agg_start_time_ts", None)
        return start + float(max_rt) if max_rt and start is not None else math.inf

    def _real_budget_spent(self) -> bool:
        """FX-D93: a version waiting on late updates must still stop at the budget, not at its next commit."""
        if self.simulated or time.time() < self._real_budget_end_wall():
            return False
        logger.info(f"max_experiment_runtime_s reached while waiting at round {self._round}; stopping run.")
        self._work_done = True
        return True

    def _next_reclaim_wall(self, channel):
        """Real: wall ts of the earliest pending selector timeout reclaim (dispatch + send_timeout_wait_s), else None."""
        hp = getattr(getattr(self, "config", None), "hyperparameters", None)
        if str(getattr(hp, "real_wake_at_timeout", True)).lower() != "true":
            return None
        sel = getattr(channel, "_selector", None)
        to = getattr(sel, "send_timeout_wait_s", None)
        skip = getattr(sel, "ordered_updates_recv_ends", ())
        sent = [t for e, t in dict(getattr(sel, "all_selected", {}) or {}).items() if e not in skip]
        if not sent or not to:
            return None
        # FX-D60: stamps are on the selector's abandon clock (avail clock once a select saw vclock_now), not epoch.
        now = self._avail_now() if getattr(sel, "_sim_now_s", None) is not None else time.time()
        due = [t + float(to) - now for t in sent if t + float(to) > now]  # a past-due one is reclaimed by the next select
        return time.time() + min(due) if due else None

    def _with_arrived_ends(self, channel, recv_ends) -> list:
        """FX-L27 (real): also read ends whose update arrived or is still owed, e.g. an abandoned end's late one."""
        recv_ends = list(recv_ends or [])
        extra = (channel.ends_with_pending_rx() | self._owed_ends(channel)) - set(recv_ends)
        return recv_ends + sorted(e for e in extra if channel.has(e))

    def _keep_newer_dispatch_inflight(self, channel, end, recv_version) -> None:
        """FX-L27: a late update from an older dispatch doesn't answer the end's newer one; keep it in flight."""
        if self.simulated or not channel.has(end):
            return
        sent = self._track_trainer_version_duration_s[end]["sent_wts_version_ts"]
        if recv_version in sent and max(sent.values()) > sent[recv_version]:  # trainers reply FIFO
            channel._ends[end].set_property(KEY_END_STATE, VAL_END_STATE_NONE)
            logger.info(f"[LATE_UPDATE] end={end[-4:]} version={recv_version}: newer dispatch still in flight")

    def _prune_version_ledger(self, end, version) -> None:
        """FX-N77: replies are FIFO, so versions older than a received one never arrive; keep the ledger bounded."""
        led = self._track_trainer_version_duration_s[end]
        for key in ("sent_wts_version_ts", "recv_wts_version_ts"):
            for v in [v for v in led[key] if v < version]:
                del led[key][v]

    def _aggregate_weights(self, tag: str) -> None:
        """Aggregate local model weights asynchronously.

        This method is overriden from one in synchronous top
        aggregator (..top_aggregator).
        """
        logger.debug(f"[AGG_START] Agg weights inside top_aggregator asyncfl, current model_version={self._round}")
        channel = self.cm.get_by_tag(tag)
        if not channel:
            logger.debug("No channel found")
            return
        if self._real_budget_spent():
            return
        _at = agg_timing(self)
        _at.begin()
        _arrivals = getattr(channel, "arrival_seq", 0)  # FX-N77: an idle pass waits for a delivery after this

        # Filter to live ends; drop ghosts that left after selection to avoid
        # blocking recv_fifo on an empty queue.
        recv_ends = channel.ends(VAL_CH_STATE_RECV)
        if recv_ends:
            recv_ends = [e for e in recv_ends if channel.has(e)]
        if not self.simulated:
            recv_ends = self._with_arrived_ends(channel, recv_ends)
        if self.simulated and recv_ends:  # FX-N56: a held pick's update is in the delivery ledger, not the channel
            recv_ends = [e for e in recv_ends if e not in self._withheld_slot_held]
        if self.simulated:
            self._sim_ingest_evicted_updates(channel)
        if not recv_ends and self.simulated and getattr(self, "_sim_reinject_when_idle", True):
            self._sim_reinject_ready_withheld()  # FX-N54
        if not recv_ends:
            if self.simulated and len(self._sim_buffer) > 0:
                recv_ends = []  # buffer still has entries to drain — don't block
            elif not self.simulated and getattr(self, "_real_drain_pending", None):
                recv_ends = []
            else:
                logger.debug(f"[AGG_RECV] no live recv ends (round={self._round}); skipping")
                # F.2: in sim, advance vclock to next availability event instead of
                # wall-sleeping — covers felix and fedbuff asyncfl starvation paths.
                if self.simulated and self._has_simulation_schedule():
                    _nxt = self._next_avail_vclock()
                    # FX-N56: a held pick's 90s timeout frees its slot, so it is a wake-up too (FX-L25).
                    _sst = [self._avail_send_ts(channel, e) for e in self._withheld_slot_held]
                    _to = self._task_timeout_s()
                    _exp = [t + _to + 1e-6 for t in _sst if t is not None and t + _to >= self._vclock.now]
                    if _exp:
                        _nxt = min(_exp) if _nxt is None else min(_nxt, min(_exp))
                    _budget = float(
                        getattr(self.config.hyperparameters, "max_experiment_runtime_s", float("inf"))
                    )
                    if _nxt is not None and _nxt > self._vclock.now and self._vclock.now < _budget:
                        self._vclock.advance(_nxt)
                        logger.info(
                            f"[SIM_STARVATION] round={self._round} no recv ends; "
                            f"vclock→{_nxt:.1f}"
                        )
                    else:
                        # Trace horizon or budget reached — stop instead of spinning.
                        self._work_done = True
                        logger.info(
                            f"[SIM_STARVATION] trace horizon or budget reached at "
                            f"vclock={self._vclock.now:.1f}s (nxt={_nxt}, "
                            f"budget={_budget:.0f}s, round={self._round}); stopping run."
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
                    wait_arrival(channel, _arrivals, 0.5)
                return
        _t_recv = time.time()
        if self.simulated:
            msg, metadata = self._sim_recv_min(channel, recv_ends)
        elif getattr(self, "_real_drain_ready_ingest", False):
            msg, metadata = self._real_drain_recv(channel, recv_ends)
        else:
            msg, metadata = next(
                channel.recv_fifo(recv_ends, 1, timeout=RECV_TIMEOUT_WAIT_S)
            )
        _at.add_recv(time.time() - _t_recv)
        end, _ = metadata
        if not msg:
            logger.debug(f"[AGG_RECV] No data from {end}; skipping it, agg_model_version={self._round}")
            return
        # T3.3 commit-checkpoint belief (real mode only — sim's own commit
        # loop already recorded it inside _sim_withhold_if_unavail).
        if not self.simulated:
            self._note_real_receipt(end)
            self._record_commit_belief(end)
            self.commit_withheld(end)  # an evicted/abandoned trainer's late update arrived
        _t_msg_start = datetime.now()  # start of per-message processing (vii)

        # A completed TRAIN attempt with no data is not an EVAL report. Free
        # its slot and version guard so a later capture can retry this model.
        if msg.get(MessageType.TASK_TO_PERFORM) == "train" and msg.get(MessageType.DATASET_SIZE) == 0:
            self._avail_free_slot_ledger(channel, end)
            self._avail_drop_inflight(end)
            self._task_ledger.pop((end, "train"), None)
            if not self.simulated:
                self._on_empty_update(end, msg)
            return

        # NOTE: Only 2 types of messages are expected here: (i) model
        # updates after task_to_perform=TRAIN with weights or (ii)
        # statistical utility updates after task_to_perform=EVAL with
        # info on stat_utility. Else, throw an error.

        # Case #1: Message after task_to_perform=TRAIN. This will
        # contain stat_utility too but will processed later. A train update may
        # carry weights as raw bytes (WEIGHTS_BYTES, lazy-deserialize) instead of
        # a live tensor — both mean "this is a model update", so check for either;
        # otherwise a train update (which also has STAT_UTILITY) would misroute to
        # the eval branch below.
        if MessageType.WEIGHTS in msg or MessageType.WEIGHTS_BYTES in msg:
            logger.debug(
                f"[AGG_RECV_WEIGHTS] received model updates from {end} "
                f"with trainer_model_version={msg[MessageType.MODEL_VERSION]}, "
                f"agg_current_version={self._round}"
            )

            if not hasattr(self, "_contributed_versions"):  # bare-init guard (tests)
                self._contributed_versions = set()
            if (end, msg[MessageType.MODEL_VERSION]) in self._contributed_versions:
                logger.info(
                    f"Duplicate contribution from {end} for model_version="
                    f"{msg[MessageType.MODEL_VERSION]} (round={self._round}, "
                    f"agg_goal_cnt={self._agg_goal_cnt}); "
                    f"ignoring."
                )
                channel.cleanup_provided_ends(end)
                return

            if msg.get(MessageType.VAL_PROBE):  # FX-N127 V2 (a): the held-out report piggybacked on a train task
                self._ingest_val_report(end, msg, "train")
            channel.set_end_property(
                end, PROP_LAST_SELECTED_ROUND, msg[MessageType.MODEL_VERSION]
            )

            channel.set_end_property(
                end, PROP_LAST_EVAL_ROUND, msg[MessageType.MODEL_VERSION]
            )
            channel.set_end_property(end, PROP_LAST_REPORT_UPDATES, getattr(self, "_n_updates", 0))
            channel.set_end_property(end, PROP_LAST_REPORT_TS, self._avail_now())
            round_start_time_tup = channel.get_end_property(end, PROP_ROUND_START_TIME)
            end = metadata[0]
            timestamp = metadata[1]
            logger.debug(
                f"round_start_time_tup={round_start_time_tup} end={end} ts={timestamp}"
            )

            # TODO: (DG) Also set the end property for task=eval done
            # at timestamp=current.

        # Case #2: Message after task_to_perform=EVAL
        elif MessageType.STAT_UTILITY in msg:
            if msg.get(MessageType.VAL_PROBE):  # F42c: held-out (nll sum, correct, n) of the model this end received
                self._ingest_val_report(end, msg, "eval")
            logger.debug(
                f"[AGG_RECV_EVAL] received eval message from {end}, "
                f"with stat_utility={msg[MessageType.STAT_UTILITY]}, "
                f"trainer_model_version={msg[MessageType.MODEL_VERSION]}, "
                f"agg_current_version={self._round}"
            )

            channel.set_end_property(
                end, PROP_STAT_UTILITY, msg[MessageType.STAT_UTILITY]
            )

            # Set last eval round to be used later for the ranking
            channel.set_end_property(
                end, PROP_LAST_EVAL_ROUND, msg[MessageType.MODEL_VERSION]
            )
            channel.set_end_property(end, PROP_LAST_REPORT_UPDATES, getattr(self, "_n_updates", 0))
            channel.set_end_property(end, PROP_LAST_REPORT_TS, self._avail_now())
            channel.set_end_property(end, PROP_LAST_PROBE_TS, self._avail_now())

            _sat_idx = msg.get(MessageType.SATELLITE_INDEX)
            if _sat_idx is not None:
                channel.set_end_property(end, PROP_SATELLITE_INDEX, int(_sat_idx))

            # TODO: (DG) Also set the end property for task=eval done
            # at timestamp=current.

            # add trainer to list of ends that have replied with eval updates
            # (async_oort tracks these for its round-end cleanup; other async
            # selectors e.g. fedbuff don't define the list — skip for them).
            if hasattr(channel._selector, "trainer_eval_recv_ends"):
                channel._selector.trainer_eval_recv_ends.append(end)
                logger.debug(
                    f"After appending {end} to trainer_eval_recv_ends: "
                    f"{len(channel._selector.trainer_eval_recv_ends)} ends"
                )

            # Remove end from selected_ends and set its state to none
            # so that it can be selected for training in this round.
            logger.debug(
                f"Eval done, will remove end {end} from selected_ends and all_selected "
                f"to allow re-selection in same round for train"
            )
            if (getattr(self, "_last_task_sent", None) or {}).get(end) == "train":
                # FX-N38: a train sent after this eval is still in flight (replies are FIFO); keep the end busy.
                logger.info(f"[LATE_EVAL] end={end[-4:]} version={msg[MessageType.MODEL_VERSION]}: newer train in flight")
            else:
                channel._selector.remove_from_selected_ends(channel._ends, end)
                channel._selector._cleanup_removed_ends(end)

            # Eval-commit timeliness telemetry (mirror of the train branch below):
            # an eval task must commit at its OWN modeled completion, not a stale
            # one. Emitting commit_gap_s/update_visibility_lag_s tagged task=eval
            # lets the analyzer/checker catch eval past-dating (the stale-sct bug)
            # separately from train. sim-only fields are None in real mode.
            if telemetry.is_enabled():
                _sct_eval = msg.get(MessageType.SIM_COMPLETION_TS)
                _ts_eval = metadata[1] if len(metadata) > 1 else None
                _commit_gap_eval = (
                    (self._vclock.now - float(_sct_eval))
                    if (self.simulated and _sct_eval is not None) else None
                )
                _ready_e, _committed_e, _vis_lag_e = self._update_visibility_lag(
                    _sct_eval, _ts_eval
                )
                _mv_eval = msg.get(MessageType.MODEL_VERSION)
                _stale_eval = (self._round - int(_mv_eval)) if _mv_eval is not None else None
                ev, fields = build_agg_round(
                    round_num=self._round,
                    staleness=[_stale_eval] if _stale_eval is not None else None,
                    contributing_trainers=[end],
                    extra={
                        "task_to_perform": "eval",
                        "sim_completion_ts_recv": float(_sct_eval) if _sct_eval is not None else None,
                        "vclock_now": getattr(self, "vclock_now", None),
                        "commit_gap_s": _commit_gap_eval,
                        "update_ready_ts": _ready_e,
                        "update_committed_ts": _committed_e,
                        "update_visibility_lag_s": [_vis_lag_e] if _vis_lag_e is not None else [],
                        **(self._link_extra(channel, end, self.link_runtime_downlink) or {}),
                    },
                )
                telemetry.emit(ev, **fields)

            return

        # Else, throw an error and return
        else:
            logger.error(
                f"Invalid message received from {end} in aggregate_weights: keys={list(msg)}"
            )
            return

        if self.reject_stale_updates == "True":
            logger.debug("Check trainer model version, disallow stale updates")
            if MessageType.MODEL_VERSION in msg:
                version = msg[MessageType.MODEL_VERSION]

            if version != self._round:
                logger.info(
                    f"Rejecting trainer update of version {version}, "
                    f"agg self._round: {self._round}. Will return."
                )
                return

        # update _track_trainer_version_duration_s to capture training
        # time
        if end not in self._track_trainer_version_duration_s.keys():
            logger.error(
                f"{end} not found in _track_trainer_version_duration_s "
                f"during aggregation"
            )
        else:
            # Use the MQTT arrival timestamp (captured when the message first landed
            # in the per-trainer rxq) so that wall_lag_s measures actual
            # send→receive latency, not commit latency. In sim mode the reorder
            # buffer delays commit by several real seconds after MQTT delivery;
            # using datetime.now() here would inflate the lag measurement by the
            # entire buffer-wait duration and fire false SEND_RECV_LAG_HIGH alerts.
            recv_wts_ts = timestamp if isinstance(timestamp, datetime) else datetime.now()
            recv_wts_version = msg[MessageType.MODEL_VERSION]

            # check0- verify that this recvd version was sent to
            # trainer
            if (
                recv_wts_version
                in self._track_trainer_version_duration_s[end][
                    "sent_wts_version_ts"
                ].keys()
            ):
                sent_wts_ts = self._track_trainer_version_duration_s[end][
                    "sent_wts_version_ts"
                ][recv_wts_version]
                # check1- sent_wts should have happened before current
                # time. Else, handle error
                if recv_wts_ts <= sent_wts_ts:
                    logger.error(
                        f"Trainer: {end}. Recv wts {recv_wts_ts} happened "
                        f"before send wts: {sent_wts_ts} "
                        f"for version {recv_wts_version}"
                    )

                # check2- recv_wts should not have happend for this
                # version before. Else, handle error
                if (
                    recv_wts_version
                    in self._track_trainer_version_duration_s[end][
                        "recv_wts_version_ts"
                    ].keys()
                ):
                    logger.error(
                        f"Trainer: {end}. Recv wts {recv_wts_ts} has already "
                        f"occured for version: {recv_wts_version}"
                    )

                # Process the recv_wts_ts and update training time
                self._track_trainer_version_duration_s[end]["recv_wts_version_ts"][
                    recv_wts_version
                ] = recv_wts_ts
                self._keep_newer_dispatch_inflight(channel, end, recv_wts_version)
                self._prune_version_ledger(end, recv_wts_version)

                wall_lag_s = (recv_wts_ts - sent_wts_ts).total_seconds()
                logger.info(
                    f"[SEND_RECV_LAG] end={end} version={recv_wts_version} "
                    f"wall_lag_s={wall_lag_s:.3f}"
                )
                # Full per-message lag decomposition into 6 components.
                _wst = msg.get(MessageType.WALL_SEND_TS)   # trainer send (float unix)
                _wrt = msg.get(MessageType.WALL_RECV_TS)   # trainer recv of agg weights (float unix)
                _rcs = msg.get(MessageType.CLIENT_TASK_TRAIN_COMPUTE_S) # modeled compute duration (float s)
                _agg_sent_unix = sent_wts_ts.timestamp() if hasattr(sent_wts_ts, "timestamp") else None
                _agg_recv_unix = recv_wts_ts.timestamp() if hasattr(recv_wts_ts, "timestamp") else None
                _agg_to_trainer = f"{float(_wrt) - _agg_sent_unix:.3f}" if (_wrt and _agg_sent_unix) else "-"
                _compute = f"{float(_rcs):.3f}" if _rcs is not None else "-"
                _post_wait = f"{float(_wst) - float(_wrt) - float(_rcs):.3f}" if (_wst and _wrt and _rcs is not None) else "-"
                _mqtt_lag = f"{_agg_recv_unix - float(_wst):.3f}" if (_wst and _agg_recv_unix) else "-"
                _queue_wait = f"{(_t_msg_start - recv_wts_ts).total_seconds():.3f}"
                _process = f"{(datetime.now() - _t_msg_start).total_seconds():.3f}"
                logger.info(
                    f"[LAG_DECOMP] end={end} version={recv_wts_version} "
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
                        # sim overrun: modeled compute exceeded budget (GPU contention).
                        # Use SIM_CLIENT_TASK_TRAIN_DURATION_S (= max(gpu, D), pure compute) — NOT
                        # SIM_COMPLETION_TS - SIM_SEND_TS, which now also includes the
                        # post-compute completion leg and is not an overrun signal.
                        _virt_elapsed = float(msg.get(MessageType.SIM_CLIENT_TASK_TRAIN_DURATION_S, 0.0))
                        if _virt_elapsed > 0.0:
                            if _virt_elapsed > _budget_s:
                                logger.warning(
                                    f"[TIMING_OVERRUN_AGG] {end[-4:]} ver={recv_wts_version} "
                                    f"budget={_budget_s:.1f}s overrun: "
                                    f"virtual_elapsed={_virt_elapsed:.2f}s "
                                    f"(excess={_virt_elapsed - _budget_s:.2f}s). "
                                    f"Reduce trainers-per-GPU or add GPUs."
                                )
                    else:
                        if wall_lag_s > _budget_s + _NETWORK_SLACK_S:
                            logger.warning(
                                f"[TIMING_OVERRUN_AGG] {end[-4:]} ver={recv_wts_version} "
                                f"budget={_budget_s:.1f}s+slack={_NETWORK_SLACK_S:.1f}s "
                                f"overrun: wall_lag={wall_lag_s:.2f}s "
                                f"(excess={wall_lag_s - _budget_s - _NETWORK_SLACK_S:.2f}s). "
                                f"Reduce trainers-per-GPU or add GPUs."
                            )

            # TODO: (DG) Can pass a flag for this later.
            allow_updates_more_than_timeout_old = True

            if ((recv_wts_ts - sent_wts_ts).total_seconds() > SEND_TIMEOUT_WAIT_S) and (
                not allow_updates_more_than_timeout_old
            ):
                # NOTE: (DG) Timeout means that an update returns with
                # latency of [timeout, infinty). While some updates
                # might be less stale, most could be very stale.
                # Instead of cherry-picking which updates to keep and
                # which to discard, we will discard all such delayed
                # updates.
                time_staleness_s = (
                    recv_wts_ts - sent_wts_ts
                ).total_seconds() - SEND_TIMEOUT_WAIT_S
                logger.info(
                    f"Update from end {end} arrived more "
                    f"than {SEND_TIMEOUT_WAIT_S} seconds after last send. "
                    f"Update is stale by time {time_staleness_s} over the "
                    f"timeout and will be discarded."
                )

                # TODO: (DG) NEEDS TESTING. Sanity check is that it
                # should not come here with ClientNotify enabled. But
                # when it did come with ClientNotify and Train->Eval
                # calling reset_end_state_to_none, it caused issues.

                # Currently, the end is now in recvd state and will be
                # removed from selected_ends in handle_recv_state in
                # the next iteration. To add the getter through
                # recv_fifo again, we will (i) remove the end from
                # selected_ends, and (ii) set the end state to none.
                logger.debug(
                    f"Attempting to remove end {end} from selected_ends and "
                    f"re-setting its channel state"
                )
                channel._selector.remove_from_selected_ends(channel._ends, end)
                channel._selector.reset_end_state_to_none(channel._ends, end)
                channel._selector._cleanup_removed_ends(end)
                return
            # NOTE: (DG) Previously had a version equality check here
            # for version sent and version received. It was supposed
            # to be equal for syncfl and help discard incorrect round
            # messages. For asyncfl too it should be equal. However it
            # is possible that after leave/join of a trainer between
            # two rounds, a new round version is sent to the trainer,
            # while it sends back the previous version sent to it.
            # This is also a valid update since it is just the
            # previous one (and there are checks on the trainer side
            # to avoid redundant updates).
            else:
                # NOTE: total_training_time_s is approximate. It only
                # captures training time for those send_wt and recv_wt
                # that complete. Timeouts are not included in this
                # time and can be observed separately.
                curr_cumulative_training_s = self._track_trainer_version_duration_s[
                    end
                ]["total_training_time_s"]
                # Both modes: the client's INTRINSIC task-train duration = max(gpu, D),
                # excluding server-side waits (§S.dur). Real anchors on the two CLIENT stamps
                # (WALL_SEND - WALL_RECV); an agg-anchored span (recv - dispatch) folds in
                # read-wait + delivery lag and inflates slow-trainer trainer_speed telemetry.
                if self.simulated:
                    round_duration_td = timedelta(
                        seconds=float(msg.get(MessageType.SIM_CLIENT_TASK_TRAIN_DURATION_S, 0.0))
                    )
                else:
                    round_duration_td = real_client_task_train_duration(
                        msg, sent_wts_ts, recv_wts_ts
                    )
                    if round_duration_td is None:  # no client stamps -> prior behavior
                        round_duration_td = recv_wts_ts - sent_wts_ts
                curr_round_time_s = round_duration_td.total_seconds()
                new_cumulative_training_s = (
                    curr_cumulative_training_s + curr_round_time_s
                )
                self._track_trainer_version_duration_s[end][
                    "total_training_time_s"
                ] = new_cumulative_training_s
                logger.debug(
                    f"Updated training time record for {end}, details: "
                    f"{self._track_trainer_version_duration_s[end]['total_training_time_s']:.1f}s total"
                )

                # Following the relaxation in asyncFL to not check for
                # model version equality at the aggregator, we do the
                # same for asyncoort too. We will set the end property
                # without doing the equality check. Round duration can
                # be calculated based on send and recv time for that
                # version to that trainer.
                logger.debug(
                    f"Setting channel property {PROP_CLIENT_TASK_TRAIN_DURATION} for "
                    f"end {end} with duration {round_duration_td}"
                )
                channel.set_end_property(
                    end, PROP_CLIENT_TASK_TRAIN_DURATION, round_duration_td
                )

        channel._selector.ordered_updates_recv_ends.append(end)
        self._updates_in_queue += 1
        self._per_round_update_list.append(end)
        if end not in self._updates_recevied:
            self._updates_recevied[end] = 1
        else:
            self._updates_recevied[end] += 1

        # Process the weights and send to optimizer. Lazy-deserialize: restore
        # the tensor from WEIGHTS_BYTES (only paid for this committed update);
        # default None so an eval-only/malformed message can't UnboundLocalError.
        weights = None
        if materialize_weights(msg, model_device(self.model)) is not None:
            weights = weights_to_model_device(msg[MessageType.WEIGHTS], self.model)
        _why = nonfinite_reason(msg, weights, nonfinite_hp(self))
        if _why:  # FX-D111
            nonfinite_reject(end, _why, self._round, msg.get(MessageType.MODEL_VERSION))
            weights = None
            msg.pop(MessageType.STAT_UTILITY, None)

        if MessageType.DATASET_SIZE in msg:
            count = msg[MessageType.DATASET_SIZE]
            channel.set_end_property(
                end, PROP_DATASET_SIZE, msg[MessageType.DATASET_SIZE]
            )

        if MessageType.MODEL_VERSION in msg:
            version = msg[MessageType.MODEL_VERSION]

        stat_utility = 0  # default
        if MessageType.STAT_UTILITY in msg:
            # Believed (PROP_STAT_UTILITY before overwrite) vs actual (incoming)
            # client utility — the staleness of the selector's belief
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

        _sat_idx = msg.get(MessageType.SATELLITE_INDEX)
        if _sat_idx is not None:
            channel.set_end_property(end, PROP_SATELLITE_INDEX, int(_sat_idx))

        logger.debug(
            f"Received weights from {end}. It was trained on model version {version}, with {count} samples. Returned stat utility {stat_utility}"
        )

        if (
            weights is not None and count > 0
        ):  # SC_TS: count = 0 means no data (it was trained on!), so ignore!
            tres = TrainResult(weights, count, version, stat_utility)
            if getattr(self, "_phase", None) is not None and stat_utility and count:
                self._phase.add(float(stat_utility) / count)  # F46: per-sample rms loss of the received model
            if getattr(self, "_dkc_stats", None) is not None:
                from flame.optimizer.bn_buffers import is_bn_stat
                from flame.selector.update_stats import flatten
                self._dkc_stats.add(flatten(weights, is_bn_stat), staleness=self._round - version)
                if stat_utility and count:  # per-sample rms loss (I9: of the received model)
                    self._dkc_losses = getattr(self, "_dkc_losses", [])
                    self._dkc_losses.append(float(stat_utility) / count)
                    self._dkc_client_losses = getattr(self, "_dkc_client_losses", [])
                    self._dkc_client_losses.append((end, float(stat_utility) / count))  # Q-AIMD paired signal
            _cs0 = time.time()
            self.cache[end] = tres   # in-memory (MemCache)
            self._agg_cycle_contributed_ends.add(end)
            self._contributed_versions.add((end, version))
            self._agg_cache_store_s = time.time() - _cs0
            logger.debug(f"received {len(self.cache)} trainer updates in cache")
            update_staleness_val = self._round - tres.version
            logger.debug(
                f"Received update from {end}. agg_version: {self._round}, trainer version: {tres.version}, update_staleness_val: {update_staleness_val}"
            )

            # Populate round statistics vars
            self._round_update_values["staleness"].append(update_staleness_val)
            self._round_update_values["stat_utility"].append(stat_utility)
            _round_dur = channel.get_end_property(end_id=end, key=PROP_CLIENT_TASK_TRAIN_DURATION)
            _trainer_speed_s = _round_dur.total_seconds() if _round_dur is not None else 0.0
            self._round_update_values["trainer_speed"].append(_trainer_speed_s)

            if telemetry.is_enabled():
                _sct_recv = msg.get(MessageType.SIM_COMPLETION_TS)
                # Buffer health (sim): commit_gap_s = how far the vclock has run
                # PAST this update's completion ts (>0 => reorder buffer backed up,
                # the staleness-inflation signature); residence_rounds = rounds it
                # sat buffered. inflight = concurrent in-flight (both modes).
                _enq_round = self._sim_enqueue_round.pop(end, self._round) if self.simulated else None
                _commit_gap_s = (self._vclock.now - float(_sct_recv)) if (self.simulated and _sct_recv is not None) else None
                # update_visibility_lag_s: aggregator-clock delay between when an
                # update became READY to aggregate and when it was COMMITTED into
                # the global model — same metric, mode-appropriate clock. Real:
                # wall(commit) - wall(MQTT arrival); should be ~0 (timely by
                # construction). Sim: vclock(commit) - sct(ready) = how far the
                # virtual clock ran past this update's modeled completion (the
                # past-dating signature). Fidelity = sim dist matches real dist.
                _ready_ts, _committed_ts, _vis_lag_s = self._update_visibility_lag(
                    _sct_recv, timestamp
                )
                ev, fields = build_agg_round(
                    round_num=self._round,
                    agg_goal=self._agg_goal,
                    agg_goal_count=self._agg_goal_cnt,
                    updates_in_queue=self._updates_in_queue,
                    staleness=[update_staleness_val],
                    stat_utility=[stat_utility],
                    trainer_speed_s=[_trainer_speed_s],
                    contributing_trainers=[end],
                    agg_observed_s={end: _trainer_speed_s},
                    extra={
                        "task_to_perform": "train",
                        "sim_completion_ts_recv": float(_sct_recv) if _sct_recv is not None else None,
                        "vclock_now": getattr(self, "vclock_now", None),
                        "commit_gap_s": _commit_gap_s,
                        "update_ready_ts": _ready_ts,
                        "update_committed_ts": _committed_ts,
                        "update_visibility_lag_s": [_vis_lag_s] if _vis_lag_s is not None else [],
                        "buf_depth": len(self._sim_buffer) if self.simulated else None,
                        "residence_rounds": (self._round - _enq_round) if _enq_round is not None else None,
                        "inflight": self._updates_in_queue,
                        **(self._link_extra(channel, end, self.link_runtime_downlink) or {}),
                    },
                )
                telemetry.emit(ev, **fields)

            # capture per trainer staleness
            if end in self._per_trainer_staleness_track.keys():
                logger.debug(f"found {end} in dict")
                self._per_trainer_staleness_track[end].append(update_staleness_val)
                logger.debug(
                    f"updated _per_trainer_staleness_track "
                    f"{self._per_trainer_staleness_track}"
                )
            else:
                logger.debug(f"NEW Entry {end} in dict")
                self._per_trainer_staleness_track[end] = []
                logger.debug(
                    f"created new list entry in dict _per_trainer_staleness_track "
                    f"{self._per_trainer_staleness_track}"
                )
                self._per_trainer_staleness_track[end].append(update_staleness_val)
                logger.debug(
                    f"updated _per_trainer_staleness_track "
                    f"{self._per_trainer_staleness_track}"
                )

            # staleness_alpha = 0.3 staleness_factor = staleness_alpha
            # * (1 / (self._round - tres.version + 1))

            # DG-FIX: check trainer version, discard if stale if
            # (tres.version == (self._round - 1)) or ((tres.version ==
            # self._round)):

            # if tres.version == self._round: logger.debug("proceeding
            #     to agg weights") self._agg_goal_weights =
            #     self.optimizer.do( self._agg_goal_weights,
            #         self.cache, total=count, version=self._round,
            #         staleness_factor=staleness_factor, ) # increment
            #         agg goal count self._agg_goal_cnt += 1 else:
            #         logger.debug("stale update from worker,
            #         discarding") return

            logger.debug("proceeding to agg weights")
            _opt0 = time.time()
            self._agg_goal_weights = self.optimizer.do(
                self._agg_goal_weights,
                self.cache,
                total=count,
                version=self._round,
                staleness_factor=0.0,
            )
            # [AGG_COMMIT_TIMING] per-commit aggregate cost: cache store (was disk
            # IO, now in-memory) + optimizer; complements SIM_BARRIER/DISTRIBUTE.
            logger.info(
                f"[AGG_COMMIT_TIMING] round={self._round} "
                f"cache_store_s={getattr(self, '_agg_cache_store_s', 0.0):.4f} "
                f"optimizer_s={time.time() - _opt0:.4f}"
            )
            # increment agg goal count
            self._agg_goal_cnt += 1
            _at.add_ingest((datetime.now() - _t_msg_start).total_seconds())

        if self._agg_goal_cnt < self._agg_goal:
            logger.debug(
                f"agg_goal_cnt={self._agg_goal_cnt} < agg_goal={self._agg_goal}, waiting for more"
            )
            channel.set_end_property(end, PROP_UPDATE_COUNT, self._updates_recevied[end])
            return

        if self._agg_goal_weights is None:
            logger.debug("failed model aggregation")
            time.sleep(1)
            return

        # set global weights, by adding scaled aggregated weights with
        # aggregation goal
        if self._agg_goal_cnt == self._agg_goal:
            logger.debug(
                f"agg_goal={self._agg_goal} reached, round={self._round}"
            )
            for trainer_update in self._per_round_update_list:
                if (
                    trainer_update
                    not in self._trainer_participation_in_round_count.keys()
                ):
                    self._trainer_participation_in_round_count[trainer_update] = 1
                    # rounds this trainer contributed to; a set, no round cap (F45 s3v crashed at 20000)
                    self._trainer_participation_in_round[trainer_update] = {self._round - 1}
                else:
                    self._trainer_participation_in_round_count[trainer_update] += 1
                    self._trainer_participation_in_round[trainer_update].add(self._round - 1)

        _t_commit = time.time()
        if getattr(self, "_phase", None) is not None and getattr(self.optimizer, "phase_step", False):
            self.optimizer.step_scale = self._phase.phi
        self.weights = self.optimizer.scale_add_agg_weights(
            self.weights, self._agg_goal_weights, self._agg_goal
        )
        self._dispatch_payload = None  # FX-D42: weights mutate in place

        # update model with global weights
        self._update_model()
        self._round_committed = True

        # decrement counter since updates consumed from queue
        self._updates_in_queue -= self._agg_goal
        self._n_updates = getattr(self, "_n_updates", 0) + self._agg_goal
        channel.set_property("n_updates", self._n_updates)  # FX-N109 I8: the eval gate's clock
        if not hasattr(self, "_version_updates"):
            self._version_updates = {}
        self._version_updates[self._round + 1] = (self._n_updates, self._avail_now())  # FX-N127: version v+1's updates, birth
        if getattr(self, "_dkc_stats", None) is not None:
            self._dynamic_kc_step(channel)

        logger.debug(
            f"====== aggregation finished for round {self._round}, "
            f"self._agg_goal_cnt: {self._agg_goal_cnt}, self._updates_recevied: "
            f"{self._updates_recevied}, self._trainer_participation_in_round_count: "
            f"{self._trainer_participation_in_round_count}"
        )
        logger.debug(
            f"After round: {self._round}, remaining _updates_in_queue: "
            f"{self._updates_in_queue}"
        )

        if self._round % 100 == 0:
            logger.info(
                f"top agg staleness list after round {self._round} is "
                f"{self._aggregator_round_avg_staleness}"
            )
            logger.debug(
                f"top agg trainer participation in rounds, after round "
                f"{self._round} is {self._trainer_participation_in_round}"
            )

        self._compute_aggregator_stats()
        if self._round % 5 == 0:
            logger.debug(f"_agg_training_stats: {self._agg_training_stats}")
        self._reset_aggregator_stats()

        # per trainer analytics
        if self._round % 100 == 0:
            for k, v in self._per_trainer_staleness_track.items():
                trainer_staleness_arr = np.array(v)
                logger.debug(
                    f"Trainer {k} staleness info. Min {np.min(trainer_staleness_arr)}, "
                    f"Max {np.max(trainer_staleness_arr)}, "
                    f"Avg {np.mean(trainer_staleness_arr)}, "
                    f"P50 {np.median(trainer_staleness_arr)}, "
                    f"P90 {np.percentile(trainer_staleness_arr, 90)}, "
                    f"P99 {np.percentile(trainer_staleness_arr, 99)}"
                )

        total_training_time_all_trainers = 0
        for k, v in self._track_trainer_version_duration_s.items():
            total_training_time_all_trainers += v["total_training_time_s"]
        avg_training_time = total_training_time_all_trainers / len(
            self._track_trainer_version_duration_s
        )
        logger.debug(
            f"Avg training time {avg_training_time} across "
            f"{len(self._track_trainer_version_duration_s)} trainers"
        )

        logger.debug("Agg goal reached, so resetting trainer end states in the channel")
        channel.cleanup_recvd_ends()

        if self.simulated:
            self._sim_hold_busy_slots(channel)
        _at.emit(self._round, time.time() - _t_commit, self.simulated, getattr(self, "vclock_now", None))

    def _pop_free_slot_ts(self, round_now):
        """Oldest freed-slot vclock (FIFO) to stamp a re-dispatch, else round_now.

        A stamp is the vclock at which a prior train commit freed a slot; it is
        always <= the live vclock (monotone), clamped defensively. Empty queue =
        cold start (round 1) or a transient with no held slot ⇒ the live frontier."""
        q = getattr(self, "_sim_free_slot_ts", None)
        if not q:
            return round_now
        ts = float(q.popleft())
        return min(ts, float(round_now)) if round_now is not None else ts

    def _sim_hold_busy_slots(self, channel) -> None:
        """Hold BUSY trainers (a compute task still outstanding) in their
        concurrency slot until their update commits.

        Sim analog of real, where the channel keeps a dispatched trainer out of
        VAL_CH_STATE_SEND until its update returns AND is aggregated (one in-flight
        update per trainer). Busy != UN_AVL: a busy trainer is AVL_TRAIN/AVL_EVAL but
        temporarily occupied, so it holds a slot in the selector's selected_ends
        (concurrency is budgeted as extra = c - len(selected_ends)) — it does NOT go
        on the unavailable list, which is for trainers that cannot participate at all.
        cleanup_recvd_ends frees a trainer the instant its message arrives (instant in
        sim); this re-blocks it so the slot is released only on commit (_sim_recv_min).
        Dropping a busy slot frees a phantom the selector refills with a NEW trainer,
        so in-flight grows toward N each round (the over-selection bug).

        Default holds the already-buffered set; with inflight_residence on it holds
        the FULL dispatched-but-not-committed set (_sim_inflight_expected, train+eval),
        so a trainer whose update has not yet drained into the buffer also can't be
        re-selected mid-flight — closing the overlap tail."""
        sel = channel._selector
        requester = sel.requester
        pending_in_buffer = set(self._sim_buffer.pending_ends())
        held = pending_in_buffer
        if self._inflight_residence:
            held = pending_in_buffer | set(self._sim_inflight_expected)
            held |= self._sim_cold_start_busy()  # first-contact ends are busy too
        # FX-D76: a late delivery doesn't retake its freed slot
        held -= set(getattr(self, "_sim_withheld_delivering", ())) | set(getattr(self, "pending_withheld", ()))
        if getattr(self, "_sim_hold_delivering_slot", True):  # FX-D90: a held slot frees at its delivery's commit
            held |= self._sim_delivering_held & pending_in_buffer
        held |= self._withheld_slot_held  # FX-N56: freed by _abandon_stalled at dispatch+90s
        busy = getattr(self, "_sim_busy_until", None)
        if busy:  # FX-N157: busy until its sct, not its early commit
            now = self._vclock.now
            for e in [e for e, t in busy.items() if t <= now]:
                del busy[e]
            held |= set(busy)
        if harness.injected("no_busy_hold"):
            held = set()

        # Release trainers no longer busy (committed, or — residence off — dispatched
        # with no buffer entry yet); they refill next round's fill pass.
        for end_id in [e for e in list(sel.all_selected.keys()) if e not in held]:
            del sel.all_selected[end_id]
            if channel.has(end_id):
                channel._ends[end_id].set_property(KEY_END_STATE, VAL_END_STATE_NONE)
            if requester in sel.selected_ends and end_id in sel.selected_ends[requester]:
                sel.selected_ends[requester].discard(end_id)

        # Block every busy trainer from re-selection, KEEPING its slot.
        for end_id in held:
            self._sim_pending_commit.add(end_id)
            if end_id not in sel.all_selected:
                sel.all_selected[end_id] = time.time()
            if requester in sel.selected_ends:
                sel.selected_ends[requester].add(end_id)
        if held:
            logger.debug(
                f"[SIM_PENDING] round={self._round} held {len(held)} busy "
                f"trainer(s) (buffered={len(pending_in_buffer)}): "
                f"{[e[-4:] for e in held]}"
            )

    def _distribute_weights(self, tag: str, task_to_perform: str = "train") -> None:
        """Distribute a global model in asynchronous FL fashion."""
        channel = self.cm.get_by_tag(tag)
        if not channel:
            logger.debug(f"channel not found for tag {tag}")
            return

        self._await_training_channel(channel)
        # wait for the configured cohort so real/sim select from the same pool
        self._await_min_trainers(channel)
        self._update_weights()

        if not self.simulated and self._real_distribute_settle_s > 0.0:
            # Settle channel state before selection (real only); 0 removes this brake.
            time.sleep(self._real_distribute_settle_s)

        # C.3: re-clock the 90s abandon to the vclock and free stalled slots so a
        # replacement is selectable this round (no-op when the gate is off).
        # Sim-only: real mode already has a native wall-clock abandon in the
        # selector itself (SEND_TIMEOUT_WAIT_S), so this would be redundant there.
        if self.simulated:
            self._abandon_stalled(channel)
        # D.1: for proactive_inflight_evict baselines (felix only), free any
        # in-flight slot the trace shows can't deliver (UN_AVL; AVL_EVAL for train, FX-D165) -- no 90s wait. Both modes:
        # trace-read eviction has no real-mode equivalent (unlike the abandon
        # above), so gating it sim-only left real-mode felix runs with no way to
        # drop a stalled UN_AVL trainer from recv_ends, hanging forever once
        # enough trainers went quiet (see Batch 4 finding 1, UNAVAILABILITY_DESIGN.md).
        self._sim_evict_unavail_inflight(channel)

        if self.trainer_event_dict is not None:
            # D.2: task-aware — also excludes AVL_EVAL from "train" dispatch and
            # AVL_TRAIN from "eval" dispatch (inert where a baseline never
            # dispatches eval, Challenge 8).
            curr_unavail_trainer_list = self.get_curr_task_ineligible_trainers(
                task_to_perform
            )
            _state_ineligible = set(curr_unavail_trainer_list)  # R27: knowledge-based only (EV22 reads its stamp)
            # invariant 2: a trainer with a withheld update stays out of the
            # eligible pool until its delivery_ts (§4.5 residence, sct→delivery_ts).
            if self._withheld_slot_held and channel._selector is not None:  # FX-N56: a selector timeout freed it
                self._withheld_slot_held.intersection_update(getattr(channel._selector, "all_selected", {}) or {})
            _wh, _ow = self.withheld_held_ends(), self.real_owed_held_ends(channel)
            _held_withheld = _wh | _ow
            if _held_withheld:
                curr_unavail_trainer_list = list(
                    set(curr_unavail_trainer_list) | _held_withheld
                )
        else:
            curr_unavail_trainer_list = []
            _wh = _ow = _state_ineligible = set()

        # exclude ends in their post-commit cooldown (until vclock >= sct + gap);
        # prune expired entries.
        _gap = getattr(self, "_sim_redispatch_gap_s", 0.0)
        _cd = getattr(self, "_sim_cooldown_until", None)
        _cooling = []
        if self.simulated and _gap > 0.0 and _cd:
            _now = self._vclock.now
            _cooling = [e for e, t in self._sim_cooldown_until.items() if t > _now]
            for e in list(self._sim_cooldown_until):
                if self._sim_cooldown_until[e] <= _now:
                    del self._sim_cooldown_until[e]
            if _cooling:
                curr_unavail_trainer_list = list(
                    set(curr_unavail_trainer_list) | set(_cooling)
                )
                logger.debug(
                    f"[SIM_REDISPATCH_GAP] round={self._round} cooling={len(_cooling)} "
                    f"gap={self._sim_redispatch_gap_s:.2f}s vclock={_now:.1f}"
                )
        if self.simulated:
            # expose cooling count so the selector holds those slots (no refill).
            channel.properties["sim_cooling_count"] = len(_cooling)

        # One-in-flight-per-trainer is enforced by _sim_hold_busy_slots (commit-side):
        # a busy trainer holds its concurrency slot in selected_ends until its update
        # commits, NOT the unavailable list (which is for UN_AVL trainers that can't
        # participate at all). Marking busy trainers unavailable here frees their slot
        # and over-selects toward N — see _sim_hold_busy_slots.
        curr_unavail_trainer_list = list(
            set(curr_unavail_trainer_list) | self._extra_unavailable_trainers()
        )
        _invisible = self._link_invisible_ends(channel)  # linkLayer.direct.visibleOnly
        if _invisible:
            curr_unavail_trainer_list = list(set(curr_unavail_trainer_list) | _invisible)
        channel.set_curr_unavailable_trainers(
            trainer_unavail_list=curr_unavail_trainer_list
        )
        # Stamp PROP_AVL_STATE on every known end (incl. in-flight ones D.1/C.3
        # just evicted) so emit_selection's avail_composition/per_trainer reflect
        # the oracular read instead of staying all-UNKNOWN.
        self._avail_stamp_end_states(channel)
        if self.trainer_event_dict is not None and channel._selector is not None:
            # FX-N55, R27: an unaware baseline must not select on the stamp.
            channel._selector.filter_by_avl_state = self.avail_select_filter
        self._stamp_exclusions(channel, task_to_perform, withheld=_wh, owed=_ow, unavail=_state_ineligible,
                               cooling=set(curr_unavail_trainer_list) - _state_ineligible - _wh - _ow)

        # Expose current availability-timeline time to selector so it can attach
        # it to selection events. _avail_now() covers both modes — real used to
        # be skipped here (see syncfl/top_aggregator.py for the parity fallout).
        channel.properties["vclock_now"] = self._avail_now()
        channel.properties["agg_round"] = self._round  # FX-D96: selector abandon events cite the round
        channel.properties["time_mode"] = "sim" if self.simulated else "real"

        # Per-baseline online oracle: refresh candidate stat-utility to true values
        # before selection. No-op unless oracle_utility_injection is enabled.
        self._inject_oracle_utilities(channel, task_to_perform)

        # Route through the shared version_key vocabulary ((round, 0) --
        # cifar10 has no intra-round iteration axis). No trainer_version_keys
        # passed, so the selector's no-repeat guard stays inert, as before.
        ends = channel.ends(VAL_CH_STATE_SEND, task_to_perform,
                            agg_version_key=self.version_key,
                            trainer_version_keys=self._task_version_keys(channel, task_to_perform))
        self.checkin_after_select(channel, ends, task_to_perform)  # F42-T1
        if not ends:
            logger.debug(f"No trainers found for tag {tag}")
            return

        # Same-version re-tasking is excluded at selection (FX-D9); a post-selection skip here
        # would leave the selector holding a slot nothing was sent to.
        _send_ends = []
        for end in list(ends):
            if end in self._track_trainer_version_duration_s:
                sent_versions = self._track_trainer_version_duration_s[end]["sent_wts_version_ts"]
                recv_versions = self._track_trainer_version_duration_s[end]["recv_wts_version_ts"]
                unreturned = [v for v in sent_versions if v not in recv_versions]
                if unreturned:
                    logger.warning(
                        f"[SELECTION_CHECK] {end} has {len(unreturned)} unreturned versions: {unreturned}"
                    )
            _send_ends.append(end)

        _round_now = self._sim_send_stamp()
        # Event-driven re-dispatch: stagger each TRAIN dispatch by the vclock at
        # which its slot freed (a prior commit), so the round-boundary cohort no
        # longer collapses to one frozen frontier. Off / eval / real ⇒ one shared
        # round_now stamp and a single serialized payload (byte-identical to before).
        _staggered = (
            self.simulated
            and getattr(self, "_sim_staggered_redispatch", False)
            and task_to_perform == "train"
        )
        # Per-end sim_send_ts: popped freed-slot stamp (staggered) else round_now.
        _end_send_ts = {}
        for end in _send_ends:
            _end_send_ts[end] = (
                self._pop_free_slot_ts(_round_now) if _staggered else _round_now
            )
        _cohort_min = min(_end_send_ts.values()) if (_staggered and _end_send_ts) else None

        # Same model goes to every recipient; serialize once unless staggered (each
        # carries its own SIM_SEND_TS so the payload must be rebuilt per end — sim
        # weights are small and dwarfed by the real GPU compute these runs do).
        base_msg = {
            MessageType.ROUND: self._round,
            MessageType.MODEL_VERSION: self._round,
            MessageType.TASK_TO_PERFORM: task_to_perform,
        }
        _shared_payload = None
        if not _staggered:
            if self.simulated:
                base_msg[MessageType.SIM_SEND_TS] = _round_now
            else:
                # T3.0: broadcast the trace-read origin so a trainer's own
                # wall-clock availability lookups anchor to the SAME point the
                # aggregator uses.
                base_msg[MessageType.AGG_START_TS] = self.agg_start_time_ts
            # FX-D42: one pickle per (version, task, stamp), not per dispatch.
            _key = (self._round, task_to_perform, base_msg.get(MessageType.SIM_SEND_TS),
                    base_msg.get(MessageType.AGG_START_TS))
            _cached = getattr(self, "_dispatch_payload", None)
            if _cached is not None and _cached[0] == _key:
                _shared_payload = _cached[1]
                base_msg.update(_cached[2])
            else:
                base_msg[MessageType.WEIGHTS_BYTES] = pack_weights(self.weights)  # FX-N77
                _shared_payload = None
            prepared = self._prepare_training_dispatch(channel, _send_ends, base_msg)
            if prepared is not base_msg or _shared_payload is None:
                _shared_payload = channel.dumps(prepared)
            # Keep immutable model bytes cached, but refresh assignment headers
            # on every dispatch, including a retry of the same model version.
            # The default no-op hook needs only the serialized payload cache.
            _header_base = dict(base_msg) if prepared is not base_msg else {}
            self._dispatch_payload = (_key, _shared_payload, _header_base)
        else:
            base_msg[MessageType.WEIGHTS_BYTES] = pack_weights(self.weights)  # FX-N77

        _send_t0 = time.time()  # [DISTRIBUTE_TIMING]
        for end in _send_ends:
            logger.debug(
                f"sending weights to {end} model_version={self._round} task={task_to_perform}"
            )
            channel.set_end_property(
                end, PROP_ROUND_START_TIME, (self._round, datetime.now())
            )
            self._record_task_dispatch(end, task_to_perform)
            if self.simulated:
                _sst = _end_send_ts[end]
                channel.set_end_property(end, PROP_SIM_SEND_TS, _sst)
                # Expected completion = dispatch vclock + this end's own
                # MODELED_DELAY_S. No fallback: unseen -> no gate entry.
                _delay = self._sim_known_delay_s.get(end)
                if _delay is not None and task_to_perform != "train" and getattr(self, "_sim_eval_expect_at_send", False):
                    _delay = 0.0
                if _delay is not None:
                    self._sim_inflight_expected[end] = _sst + _delay
                # A new outstanding update: ingest it even if `end` committed earlier this cycle (FX-D6).
                getattr(self, "_sim_committed", set()).discard(end)
                if not hasattr(self, "_sim_dispatch_wall"):  # bare-init guard (tests)
                    self._sim_dispatch_wall = {}
                self._sim_dispatch_wall[end] = time.time()
                if _staggered:
                    _m = dict(base_msg)
                    _m[MessageType.SIM_SEND_TS] = _sst
                    _m = self._prepare_training_dispatch(channel, [end], _m)
                    payload = channel.dumps(_m)
                else:
                    payload = _shared_payload
                if telemetry.is_enabled():
                    _prior = self._sim_last_commit_sct.get(end)
                    ev, f = build_dispatch(
                        round_num=self._round, end_id=end, task=task_to_perform,
                        time_mode="sim", sim_send_ts=float(_sst),
                        redispatch_stagger_s=(float(_sst - _cohort_min)
                                              if _cohort_min is not None else 0.0),
                        held_s=(float(_round_now - _prior) if _prior is not None else None),
                        staggered=_staggered,
                        extra=self._link_extra(channel, end, self.link_runtime_uplink),
                    )
                    telemetry.emit(ev, **f)
            else:
                payload = _shared_payload
            channel.send_payload(end, payload)

            if end not in self._track_trainer_version_duration_s:
                self._track_trainer_version_duration_s[end] = {
                    "last_send_wts_ts": -1,
                    "sent_wts_version_ts": {},
                    "recv_wts_version_ts": {},
                    "total_training_time_s": -1,
                }

            self._track_trainer_version_duration_s[end]["sent_wts_version_ts"][
                self._round
            ] = datetime.now()

        if _send_ends:
            logger.info(
                f"[DISTRIBUTE_TIMING] round={self._round} n_sends={len(_send_ends)} "
                f"staggered={_staggered} "
                f"send_wall_s={time.time() - _send_t0:.3f}"
            )

    def compose(self) -> None:
        """Compose role with tasklets."""
        super().compose()

        with CloneComposer(self.composer) as _:
            task_internal_init = Tasklet("internal_init", self.internal_init)

            task_reset_agg_goal_vars = Tasklet(
                "reset_agg_goal_vars", self._reset_agg_goal_variables
            )

            # Created separate put tasklets for train and eval
            task_put_train = Tasklet("distribute", self.put, TAG_DISTRIBUTE, "train")

            task_put_eval = Tasklet("distribute", self.put, TAG_DISTRIBUTE, "eval")

            # TODO: (DG) Update later, task_get_weights gets both
            # weights from train and eval tasks. Will create a cleaner
            # separation later.
            task_get_weights = Tasklet("aggregate", self.get, TAG_AGGREGATE)

        c = self.composer
        c.unlink()

        loop = Loop(loop_check_fn=lambda: self._work_done)
        # create a loop object for asyncfl to manage concurrency as
        # well as aggregation goal
        asyncfl_loop = Loop(loop_check_fn=self._async_inner_loop_done)

        # chain them again with new tasklets introduced in this class
        (
            task_internal_init
            >> c.tasklet("load_data")
            >> c.tasklet("initialize")
            >> loop(
                task_reset_agg_goal_vars
                >> asyncfl_loop(task_put_train >> task_put_eval >> task_get_weights)
                >> c.tasklet("train")
                >> c.tasklet("evaluate")
                >> c.tasklet("analysis")
                >> c.tasklet("save_metrics")
                >> c.tasklet("checkpoint")
                >> c.tasklet("inc_round")
            )
            >> c.tasklet("inform_end_of_training")
            >> c.tasklet("save_params")
            >> c.tasklet("save_model")
        )

    def _async_inner_loop_done(self) -> bool:
        """Inner loop exit: agg goal met, or the run is stopping (starvation stop, sim
        wall ceiling) -- else a stop set mid-cycle spins until the goal (as fwdllm)."""
        self._check_sim_wall_ceiling()
        return self._agg_goal_cnt == self._agg_goal or self._work_done

    @classmethod
    def get_func_tags(cls) -> list[str]:
        """Return a list of function tags defined in the top level
        aggregator role."""
        return [TAG_DISTRIBUTE, TAG_AGGREGATE]
