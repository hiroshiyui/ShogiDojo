"""The NNUE training loop.

There are no epochs: the dataset has billions of positions, so training is
measured in positions seen. Every ``save_every`` positions the network is
measured on validation positions, and a checkpoint and an ``nn.bin`` for
YaneuraOu are written.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch

from .data import PackedSfenReader
from .model import NnueModel, training_loss
from .nnue_file import from_model, write_nnue
from .paths import resolve_path

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """All settings; ``configs/nnue/*.yaml`` explains them."""

    train_data: str
    val_data: str
    output_dir: str
    train_start: int = 0
    train_count: int | None = None
    val_start: int = 0
    val_count: int = 1_000_000
    feature_set: str = "kp"
    width: int = 256
    total_positions: int = 1_000_000_000
    batch_size: int = 16384
    learning_rate: float = 1e-3
    final_learning_rate: float = 1e-5
    warmup_positions: int = 10_000_000
    result_weight: float = 0.2
    score_scale: float = 600.0
    save_every: int = 100_000_000
    log_every: int = 10_000_000
    threads: int = 4
    seed: int = 0

    @classmethod
    def from_dict(cls, values: dict) -> "TrainingConfig":
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        return cls(**values)


def learning_rate_at(config: TrainingConfig, positions: int) -> float:
    """Rises during the warmup, then falls along half a cosine wave."""
    if positions < config.warmup_positions:
        return config.learning_rate * (positions + 1) / config.warmup_positions
    span = max(1, config.total_positions - config.warmup_positions)
    progress = min(1.0, (positions - config.warmup_positions) / span)
    low, high = config.final_learning_rate, config.learning_rate
    return low + (high - low) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def validate(model: NnueModel, reader: PackedSfenReader, device: torch.device | str,
             result_weight: float, score_scale: float) -> dict[str, float]:
    """Measure a network on positions it was not trained on.

    Returns ``loss`` (what training minimizes), ``score_loss`` (compared with
    the engine's scores only) and ``result_loss`` (compared with the real
    results only). Lower is better for all three.
    """
    model.eval()
    totals = torch.zeros(3, device=device)
    for batch in reader.batches():
        batch = batch.to(device)
        output = model(batch.pieces, batch.kings)
        totals += torch.stack([
            training_loss(output, batch.scores, batch.results, weight, score_scale)
            for weight in (result_weight, 0.0, 1.0)])
    model.train()
    loss, score_loss, result_loss = (totals / reader.num_batches).tolist()
    return {"loss": loss, "score_loss": score_loss, "result_loss": result_loss}


class NnueTrainer:
    """Trains one network; see the module docstring."""

    def __init__(self, config: TrainingConfig, device: str | None = None):
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(config.seed)
        self.model = NnueModel(config.feature_set, config.width).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate,
            fused=self.device.type == "cuda")
        self.step = 0
        self.best_loss = math.inf
        on_gpu = self.device.type == "cuda"
        self.train_reader = PackedSfenReader(
            config.train_data, config.batch_size, config.train_start, config.train_count,
            config.threads, pin_memory=on_gpu)
        self.val_reader = PackedSfenReader(
            config.val_data, config.batch_size, config.val_start, config.val_count,
            config.threads, pin_memory=on_gpu)
        self._check_no_overlap()
        self.output_dir = resolve_path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _check_no_overlap(self) -> None:
        train, val = self.train_reader, self.val_reader
        if (train.path.samefile(val.path)
                and train.start < val.start + val.count
                and val.start < train.start + train.count):
            raise ValueError("training and validation positions overlap")

    @property
    def positions(self) -> int:
        """Positions trained on so far."""
        return self.step * self.config.batch_size

    def train(self) -> None:
        config = self.config
        total_steps = config.total_positions // config.batch_size
        save_steps = max(1, config.save_every // config.batch_size)
        log_steps = max(1, config.log_every // config.batch_size)
        logger.info("Training %s (width %d) on %s, %s of %s positions done",
                    config.feature_set, config.width, self.device,
                    f"{self.positions:,}", f"{total_steps * config.batch_size:,}")
        if self.train_reader.count < config.total_positions:
            logger.info("The training data has %s positions, so it is used more than once",
                        f"{self.train_reader.count:,}")
        running, since, clock = torch.zeros((), device=self.device), 0, time.monotonic()
        batches = self.train_reader.batches(first=self.step, repeat=True)
        try:
            while self.step < total_steps:
                rate = learning_rate_at(config, self.positions)
                for group in self.optimizer.param_groups:
                    group["lr"] = rate
                batch = next(batches).to(self.device)
                output = self.model(batch.pieces, batch.kings)
                loss = training_loss(output, batch.scores, batch.results,
                                     config.result_weight, config.score_scale)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                self.model.clip_weights()
                self.step += 1
                running += loss.detach()
                since += 1
                if self.step % log_steps == 0:
                    mean = running.item() / since  # .item() waits for the GPU
                    if not math.isfinite(mean):
                        raise FloatingPointError("the loss is not a number any more")
                    speed = since * config.batch_size / (time.monotonic() - clock)
                    left = (total_steps - self.step) * config.batch_size / speed / 3600
                    logger.info("%s positions | loss %.6f | lr %.2e | %s pos/s | %.1f h left",
                                f"{self.positions:,}", mean, rate, f"{speed:,.0f}", left)
                    running.zero_()
                    since, clock = 0, time.monotonic()
                if self.step % save_steps == 0 or self.step == total_steps:
                    started = time.monotonic()
                    self._validate_and_save()
                    clock += time.monotonic() - started  # do not count it as training
        finally:
            batches.close()

    def _validate_and_save(self) -> None:
        result = validate(self.model, self.val_reader, self.device,
                          self.config.result_weight, self.config.score_scale)
        logger.info("Validation at %s positions: loss %.6f, score loss %.6f, result loss %.6f",
                    f"{self.positions:,}", result["loss"], result["score_loss"],
                    result["result_loss"])
        best = result["loss"] < self.best_loss
        if best:
            self.best_loss = result["loss"]
        network = from_model(self.model)
        # A folder per network, because YaneuraOu wants the name "nn.bin".
        names = [f"{self.positions // 1_000_000:05d}M"] + (["best"] if best else [])
        for name in names:
            folder = self.output_dir / name
            folder.mkdir(exist_ok=True)
            write_nnue(network, folder / "nn.bin")
        self.save(self.output_dir / "last.pt")

    def save(self, path: Path) -> None:
        """Save everything needed to continue. An interruption keeps the old file."""
        temporary = path.with_suffix(".tmp")
        torch.save({
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "step": self.step, "best_loss": self.best_loss, "config": asdict(self.config),
        }, temporary)
        os.replace(temporary, path)

    def resume(self, path: str | Path) -> None:
        """Continue from :meth:`save`; the data continues at the same place."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        for name in ("feature_set", "width", "batch_size", "train_data", "train_start"):
            old, new = state["config"][name], getattr(self.config, name)
            if old != new:
                raise ValueError(f"cannot resume: {name} was {old!r}, now {new!r}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step, self.best_loss = state["step"], state["best_loss"]


