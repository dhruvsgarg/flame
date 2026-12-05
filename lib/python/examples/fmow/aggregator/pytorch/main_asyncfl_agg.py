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
"""FMoW asynchronous FL using Flame's asyncfl and FedBuff."""

from flame.mode.horizontal.asyncfl.top_aggregator import TopAggregator

from fmow_agg_common import FMoWAggregatorMixin, run_aggregator

_FMOW_ASYNC_TIMEOUT_S = 6 * 60 * 60


class PyTorchFMoWAsyncAggregator(FMoWAggregatorMixin, TopAggregator):
    """Reuse the satellite workload without imposing synchronous quorum policy."""

    fl_type = "async, fedbuff"

    def __init__(self, config, log_to_wandb=False):
        # Growing captured datasets can take longer than Flame's 90s task
        # timeout. Apply workload defaults before channels create selectors.
        hp = config.hyperparameters
        if getattr(hp, "send_timeout_wait_s", None) is None:
            hp.send_timeout_wait_s = config.selector.kwargs.get(
                "send_timeout_wait_s", _FMOW_ASYNC_TIMEOUT_S)
        if getattr(hp, "trainer_recv_wall_timeout_s", None) is None:
            hp.trainer_recv_wall_timeout_s = _FMOW_ASYNC_TIMEOUT_S
        if config.selector.sort.value == "async_oort":
            self.fl_type = "async, felix"
        super().__init__(config, log_to_wandb)
        self.reject_stale_updates = config.hyperparameters.reject_stale_updates or False

    def internal_init(self):
        super().internal_init()
        # An update may contribute only once its modeled upload has arrived.
        self._sim_clock_jump_clamp = False


if __name__ == "__main__":
    run_aggregator(PyTorchFMoWAsyncAggregator)
