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
"""FMoW model, data, evaluation and host waits shared by FL entrypoints."""

import logging
import os
import sys
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

# wandb setup
import wandb
from flame.config import Config
from flame.dataset import Dataset

from pathlib import Path
import torch.utils.data as data_utils

# FMoW Imports
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from fmow.simulation import SatelliteSimulation
from model import build_model
from fmow_dataset import FMoWDataset

def initialize_wandb(fl_type):
    wandb.init(
        project="ft-distr-ml",
        config={
            "client_learning_rate": 0.25,
            "architecture": "CNN",
            "dataset": "FMoW",
            "fl-type": fl_type,
            "agg_rounds": 750,
            "trainer_epochs": 1,
            "config": "hetero",
            "alpha": 100,
            "failures": "No failure",
            "total clients N": 100,
            "client agg goal K": 10,
            "server_batch_size": 32,
            "client_batch_size": 32,
            "comments": "Fedavg SyncFL no failure run",
        },
    )


logger = logging.getLogger(__name__)


class FMoWAggregatorMixin(SatelliteSimulation):
    """Workload helpers; the Flame parent owns aggregation and scheduling."""

    def _sim_recv_timeout_s(self, ends):
        timeout = float(getattr(self.config.hyperparameters, "trainer_recv_wall_timeout_s", 600))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("trainer_recv_wall_timeout_s must be finite and positive")
        return timeout

    def _await_training_channel(self, channel):
        if getattr(self, "_join_barrier_done", False):
            return
        timeout = float(getattr(self.config.hyperparameters, "min_trainers_join_timeout_s", 600))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("min_trainers_join_timeout_s must be finite and positive")
        deadline = time.monotonic() + timeout
        if channel.await_join(timeout=timeout):
            raise TimeoutError("No trainer joined before the startup deadline")
        required = int(getattr(self.config.hyperparameters, "min_trainers_to_start", 0) or 0)
        while len(channel._ends) < required:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Only {len(channel._ends)}/{required} trainers joined; inspect trainer startup logs")
            time.sleep(0.1)

    def __init__(self, config: Config, log_to_wandb: bool = False) -> None:
        """Initialize a class instance."""
        self._init_satellite_simulation(config, role="aggregator")
        self.model = None
        self.dataset: Dataset = None

        self.device = None
        self.test_loader = None

        self.learning_rate = self.config.hyperparameters.learning_rate
        self.batch_size = self.config.hyperparameters.batch_size or 16

        self.loss_list = []

        self.log_to_wandb = log_to_wandb
        if self.log_to_wandb:
            initialize_wandb(self.fl_type)

    def initialize(self):
        """Initialize role."""
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.model = build_model(self.fmow_cfg.dataset.num_classes).to(self.device)


    def load_data(self) -> None:
        """Load a test dataset."""
        fmow_dataset = FMoWDataset(self.fmow_cfg.dataset.root_dir)
        fmow_dataset.set_transform(self.fmow_cfg.dataset.image_size)
        test_indices = fmow_dataset.get_split_indices("test").tolist()
        dataset = data_utils.Subset(fmow_dataset, test_indices)

        test_kwargs = {
            "batch_size": self.batch_size,
            "shuffle": False,
            "num_workers": 0,  # Changed from 2 to 0 - reduces CPU RAM usage
            "pin_memory": True,  # Use pinned memory for faster CPU->GPU transfers
        }

        self.test_loader = torch.utils.data.DataLoader(dataset, **test_kwargs)

        # store data into dataset for analysis (e.g., bias)
        self.dataset = Dataset(dataloader=self.test_loader)

    def train(self) -> None:
        """Train a model."""
        # Implement this if testing is needed in aggregator
        pass

    def _update_model(self):
        super()._update_model()
        self._fmow_committed_round = self._round

    def evaluate(self, *, final=False) -> None:
        """Evaluate (test) a model."""
        if not final:
            if getattr(self, "_round_committed", True) is False:
                return
        # Gate eval cadence (evalEveryNRounds) instead of evaluating every round;
        # the full test pass dominates per-round cost at n300. Used by the
        # FedDance arm (this is its aggregator stack). Always eval round 1.
        eval_every = (
            getattr(self.config.hyperparameters, "eval_every_n_rounds", 10) or 10
        )
        is_last_round = self._round >= self._rounds
        if not final and self._round != 1 and (self._round % eval_every != 0) and not is_last_round:
            return
        self._wait_for_fmow_evaluation()
        # Off the critical path: snapshot weights now, run the test-set forward
        # pass in a background thread so the aggregator keeps progressing.
        # At shutdown no more commits can occur; score the committed model
        # directly, bypassing both periodic cadence gates.
        eval_model = self.model if final else self._eval_snapshot_model()
        if eval_model is None:
            return
        round_num = getattr(self, "_fmow_committed_round", 0) if final else self._round
        test_loader, device = self.test_loader, self.device

        def _job():
            try:
                eval_model.eval()
                total_batches = len(test_loader)
                logger.info(f"[EVAL_START] round={round_num} total_batches={total_batches} device={device}")
                test_loss = 0
                correct = 0
                total = 0
                with torch.no_grad():
                    for i, (data, target) in enumerate(test_loader):
                        data, target = data.to(device), target.to(device)
                        output = eval_model(data)
                        test_loss += F.cross_entropy(output, target, reduction="sum").item()
                        pred = output.argmax(dim=1, keepdim=True)
                        correct += pred.eq(target.view_as(pred)).sum().item()
                        total += data.size(0)
                        if i % 100 == 0:
                            logger.info(f"[EVAL_PROGRESS] round={round_num} batch={i}/{total_batches} samples={total}")

                logger.info(f"[EVAL_COMPLETE] round={round_num} samples={total} final={final}")
                self._eval_emit(round_num, test_loss / total, correct / total)
                self._fmow_last_scored_round = round_num
            except Exception as e:  # Periodic eval must never break training.
                if final:
                    raise
                logger.warning(f"[ASYNC_EVAL] failed (non-fatal): {e}")
            finally:
                self._eval_release()

        if final or is_last_round:
            _job()
        else:
            import threading
            self._fmow_eval_thread = threading.Thread(target=_job, daemon=False)
            self._fmow_eval_thread.start()

        # print to save to file
        logger.debug(f"loss list at fmow agg: {self.loss_list}")

    def _wait_for_fmow_evaluation(self):
        thread = getattr(self, "_fmow_eval_thread", None)
        if thread is not None:
            thread.join()

    def save_model(self):
        """Finish run artifacts even when the horizon stops a partial cycle."""
        self._wait_for_fmow_evaluation()
        round_num = getattr(self, "_fmow_committed_round", 0)
        directory = Path(os.environ.get("FLAME_TELEMETRY_DIR", "telemetry")).parent / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "final.pt"
        blob = {
            "round": round_num,
            "sim_time_s": float(self._vclock.now) if self.simulated else time.time() - self.agg_start_time_ts,
            "wall_ts": time.time(),
            "time_mode": self.time_mode,
            "state_dict": {k: v.detach().to("cpu", copy=True)
                           for k, v in self.model.state_dict().items()},
        }
        torch.save(blob, path.with_suffix(".pt.tmp"))
        path.with_suffix(".pt.tmp").replace(path)
        logger.info(f"[FINAL_CHECKPOINT] round={round_num} path={path}")
        if getattr(self, "_fmow_last_scored_round", None) != round_num:
            self.evaluate(final=True)
        super().save_model()

    def check_and_sleep(self) -> None:
        """Induce transient unavailability"""
        # Implement this if transient unavailability need to be
        # emulated in aggregator
        pass


def run_aggregator(aggregator_class):
    import argparse

    from flame.launch.cli import exit_after_run, load_config_from_argv

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--log_to_wandb", action="store_true")
    parser.add_argument("--wandb_run_name", type=str)
    args, _ = parser.parse_known_args()

    config = load_config_from_argv()

    a = aggregator_class(config, args.log_to_wandb)

    from flame import telemetry

    telemetry.configure(role="aggregator", end_id=config.job.job_id)

    a.compose()
    a.run()

    exit_after_run()
