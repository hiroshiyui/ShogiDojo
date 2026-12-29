"""Tests for BonanzaTrainer's optional training features.

Coverage goals:
  - make_lr_lambda: warmup ramp, constant / cosine / step shapes,
    validation of bad configs.
  - Optimizer selection (adam / adamw / sgd) and bad names.
  - LR scheduler inside train(): reaches the expected final LR, state is
    checkpointed and restored on resume (resumed run == uninterrupted
    run), old checkpoints without scheduler state still resume,
    streaming datasets need an explicit total_steps.
  - Mid-epoch resume: same final weights as an uninterrupted run, no
    position repeated or lost, clear error for other data, old and
    streaming checkpoints continue at the next epoch.
  - AMP: disabled with a warning on CPU; on CUDA trains, keeps losses
    finite and checkpoints the grad-scaler state.
  - Validation: evaluate() metrics and side-effect freedom,
    bonanza_best.pt tracking, best_val_loss restored on resume.
  - init_from (fine-tuning): loads only the weights, refuses another
    network size, validates before training, and saves bonanza_best.pt
    only for an improvement.
  - eval_weight: target mixing, missing evaluations, validation against
    real results, and a clear error for data without evaluations.
  - distill: loss against the teacher's answers, a teacher that never
    changes and is not saved, validation against real moves and results.
  - log_every_steps progress logging.
  - PackedDataset.split / shard_ids subsets.
  - train_bonanza.py --val-fraction and --init-from; configs/bonanza/v2.yaml,
    v3.yaml and v3_finetune.yaml.
"""

from __future__ import annotations

import logging
import math
import sys

import pytest
import torch
import yaml

from shogi_dojo.bonanza.annotations import MISSING
from shogi_dojo.bonanza.dataset import StreamingSupervisedDataset
from shogi_dojo.bonanza.network import AlphaZeroNetwork, architecture_from_state_dict
from shogi_dojo.bonanza.packed import PackedDataset, preprocess_csa_files
from shogi_dojo.bonanza.trainer import (
    BonanzaTrainer,
    EpochShuffleSampler,
    blend_value_target,
    make_lr_lambda,
)
from tests.bonanza.test_packed import _REPO_ROOT, _write_games


def _cfg(checkpoint_dir, **training) -> dict:
    cfg = {
        "model": {"num_blocks": 1, "num_filters": 8, "value_head_hidden": 8},
        "training": {
            "epochs": 2,
            "batch_size": 4,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "lambda_value": 0.5,
            "checkpoint_dir": str(checkpoint_dir),
            "save_every": 1,
            "num_workers": 0,
        },
    }
    cfg["training"].update(training)
    return cfg


@pytest.fixture
def packed_dir(tmp_path):
    """6 games in 6 shards (one game per shard) → ~20 samples."""
    out = tmp_path / "packed"
    preprocess_csa_files(_write_games(tmp_path, 6), out, files_per_shard=1)
    return out


def _lr(trainer: BonanzaTrainer) -> float:
    return trainer.optimizer.param_groups[0]["lr"]


# ---------------------------------------------------------------------------
# make_lr_lambda
# ---------------------------------------------------------------------------


class TestLrLambda:
    def test_constant_with_warmup(self):
        f = make_lr_lambda({"type": "constant", "warmup_steps": 4}, total_steps=None)
        assert [f(s) for s in range(6)] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]

    def test_cosine_shape(self):
        f = make_lr_lambda(
            {"type": "cosine", "warmup_steps": 10, "min_lr_ratio": 0.1}, total_steps=110,
        )
        assert f(10) == pytest.approx(1.0)
        assert f(60) == pytest.approx(0.55)   # halfway: (1 + 0.1) / 2
        assert f(110) == pytest.approx(0.1)
        assert f(500) == pytest.approx(0.1)   # clamped after the end
        values = [f(s) for s in range(10, 111)]
        assert all(a >= b for a, b in zip(values, values[1:]))  # monotone decay

    def test_step_decay(self):
        f = make_lr_lambda(
            {"type": "step", "milestones": [0.5, 0.75], "gamma": 0.1}, total_steps=100,
        )
        assert f(49) == 1.0
        assert f(50) == pytest.approx(0.1)
        assert f(75) == pytest.approx(0.01)

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="lr_schedule.type"):
            make_lr_lambda({"type": "linear"}, total_steps=10)

    def test_decay_without_total_steps_raises(self):
        with pytest.raises(ValueError, match="total_steps"):
            make_lr_lambda({"type": "cosine"}, total_steps=None)

    def test_bad_schedule_rejected_at_trainer_construction(self, tmp_path):
        with pytest.raises(ValueError, match="lr_schedule.type"):
            BonanzaTrainer(_cfg(tmp_path, lr_schedule={"type": "nope"}))


# ---------------------------------------------------------------------------
# Optimizer selection
# ---------------------------------------------------------------------------


class TestOptimizer:
    @pytest.mark.parametrize("name, cls", [
        (None, torch.optim.Adam),          # default stays v1's Adam
        ("adam", torch.optim.Adam),
        ("adamw", torch.optim.AdamW),
        ("sgd", torch.optim.SGD),
    ])
    def test_selection(self, tmp_path, name, cls):
        extra = {} if name is None else {"optimizer": name}
        trainer = BonanzaTrainer(_cfg(tmp_path, **extra))
        assert type(trainer.optimizer) is cls

    def test_sgd_uses_nesterov_momentum(self, tmp_path):
        trainer = BonanzaTrainer(_cfg(tmp_path, optimizer="sgd"))
        group = trainer.optimizer.param_groups[0]
        assert group["momentum"] == 0.9 and group["nesterov"]

    def test_unknown_optimizer_raises(self, tmp_path):
        with pytest.raises(ValueError, match="optimizer"):
            BonanzaTrainer(_cfg(tmp_path, optimizer="lion"))


# ---------------------------------------------------------------------------
# LR scheduler inside train()
# ---------------------------------------------------------------------------


class TestSchedulerInTraining:
    def test_cosine_reaches_min_lr_at_end(self, tmp_path, packed_dir):
        ds = PackedDataset(packed_dir)
        cfg = _cfg(tmp_path / "ckpt", lr_schedule={"type": "cosine", "min_lr_ratio": 0.05})
        trainer = BonanzaTrainer(cfg)
        trainer.train(ds)
        assert _lr(trainer) == pytest.approx(1e-3 * 0.05)

    def test_default_schedule_keeps_lr_constant(self, tmp_path, packed_dir):
        trainer = BonanzaTrainer(_cfg(tmp_path / "ckpt"))
        trainer.train(PackedDataset(packed_dir))
        assert _lr(trainer) == pytest.approx(1e-3)

    def test_resume_matches_uninterrupted_run(self, tmp_path, packed_dir):
        ds = PackedDataset(packed_dir)
        # Pin total_steps so the 1-epoch "interrupted" run follows the
        # same 3-epoch schedule as the full run.
        sched = {
            "type": "cosine", "warmup_steps": 2, "min_lr_ratio": 0.01,
            "total_steps": 3 * math.ceil(len(ds) / 4),
        }

        full = BonanzaTrainer(_cfg(tmp_path / "a", epochs=3, lr_schedule=sched))
        full.train(ds)

        part = BonanzaTrainer(_cfg(tmp_path / "b", epochs=1, lr_schedule=sched))
        part.train(ds)
        mid_lr = _lr(part)

        resumed = BonanzaTrainer(_cfg(tmp_path / "b", epochs=3, lr_schedule=sched))
        resumed.resume_from(str(tmp_path / "b" / "bonanza_epoch_0001.pt"))
        resumed.train(ds)

        assert mid_lr > _lr(full)  # sanity: LR actually decayed after epoch 1
        assert resumed.scheduler.last_epoch == full.scheduler.last_epoch
        assert _lr(resumed) == pytest.approx(_lr(full))

    def test_checkpoint_without_scheduler_state_still_resumes(self, tmp_path, packed_dir):
        ds = PackedDataset(packed_dir)
        trainer = BonanzaTrainer(_cfg(tmp_path, epochs=1))
        trainer.train(ds)
        path = tmp_path / "bonanza_epoch_0001.pt"
        ckpt = torch.load(path, weights_only=True)
        for key in ("scheduler_state_dict", "scaler_state_dict", "best_val_loss"):
            ckpt.pop(key, None)  # what a v1 checkpoint looks like
        torch.save(ckpt, path)

        resumed = BonanzaTrainer(_cfg(tmp_path, epochs=2, lr_schedule={"type": "cosine"}))
        resumed.resume_from(str(path))
        assert resumed.best_val_loss == math.inf
        resumed.train(ds)  # must not raise

    def test_streaming_decay_needs_total_steps(self, tmp_path):
        files = _write_games(tmp_path, 2)
        ds = StreamingSupervisedDataset(csa_files=files, buffer_size=2, seed=0)
        trainer = BonanzaTrainer(_cfg(tmp_path / "c", lr_schedule={"type": "cosine"}))
        with pytest.raises(ValueError, match="total_steps"):
            trainer.train(ds)

        trainer = BonanzaTrainer(
            _cfg(tmp_path / "d", lr_schedule={"type": "cosine", "total_steps": 10}),
        )
        trainer.train(ds)
        assert trainer.scheduler.last_epoch > 0


# ---------------------------------------------------------------------------
# Mid-epoch resume
# ---------------------------------------------------------------------------


class _Stop(Exception):
    """Stands in for a crash or Ctrl-C in the middle of an epoch."""


def _train_until_step(trainer: BonanzaTrainer, step: int, *args, **kwargs) -> None:
    """Run ``trainer.train(...)`` but die right after checkpoint ``step`` is saved."""
    save = trainer._save_checkpoint

    def save_then_stop(**kw):
        save(**kw)
        if kw["global_step"] == step:
            raise _Stop

    trainer._save_checkpoint = save_then_stop
    with pytest.raises(_Stop):
        trainer.train(*args, **kwargs)


class TestEpochShuffleSampler:
    def test_order_is_a_reproducible_shuffle(self):
        a, b = EpochShuffleSampler(100, seed=5), EpochShuffleSampler(100, seed=5)
        a.set_epoch(1)
        b.set_epoch(1)
        assert list(a) == list(b) != list(range(100))
        assert sorted(a) == list(range(100))

    def test_order_changes_with_epoch_and_seed(self):
        a, b = EpochShuffleSampler(100, seed=5), EpochShuffleSampler(100, seed=9)
        first = list(a)
        assert first != list(b)
        a.set_epoch(1)
        assert first != list(a)

    @pytest.mark.parametrize("start", [0, 1, 7, 37, 100])
    def test_start_skips_exactly_the_first_samples(self, start, monkeypatch):
        # A small chunk size, so the skip also lands inside later chunks.
        monkeypatch.setattr(EpochShuffleSampler, "_CHUNK", 8)
        sampler = EpochShuffleSampler(100, seed=5)
        full = list(sampler)
        sampler.set_epoch(0, start=start)
        assert list(sampler) == full[start:]
        assert len(sampler) == 100  # the LR schedule needs the full length


class TestMidEpochResume:
    # Batches of 4 over the ~20 positions of ``packed_dir``.
    _TRAINING = {
        "epochs": 2, "save_every_steps": 1, "log_every_steps": 1,
        "lr_schedule": {"type": "cosine", "warmup_steps": 2},
    }

    @pytest.fixture(autouse=True)
    def _on_cpu(self, monkeypatch):
        # GPU results differ slightly between two identical runs, which
        # would hide small resume errors. The CPU repeats them exactly.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    @pytest.mark.parametrize("num_workers", [0, 2])
    @pytest.mark.parametrize("where", ["middle", "end of epoch 1", "epoch 2"])
    def test_same_result_as_uninterrupted_run(
        self, tmp_path, packed_dir, where, num_workers,
    ):
        ds = PackedDataset(packed_dir)
        per_epoch = math.ceil(len(ds) / 4)
        step = {"middle": 2, "end of epoch 1": per_epoch, "epoch 2": per_epoch + 2}[where]
        cfg = _cfg(tmp_path / "a", num_workers=num_workers, **self._TRAINING)

        # Same torch seed → same initial weights and same shuffle seed.
        torch.manual_seed(0)
        full = BonanzaTrainer(cfg)
        full.train(ds, val_dataset=ds)

        cfg["training"]["checkpoint_dir"] = str(tmp_path / "b")
        torch.manual_seed(0)
        _train_until_step(BonanzaTrainer(cfg), step, ds, val_dataset=ds)

        torch.manual_seed(123)  # a new process has a different random state
        resumed = BonanzaTrainer(cfg)
        resumed.resume_from(str(tmp_path / "b" / f"bonanza_step_{step:08d}.pt"))
        resumed.train(ds, val_dataset=ds)

        assert resumed.best_val_loss == pytest.approx(full.best_val_loss)
        for name, value in full.network.state_dict().items():
            torch.testing.assert_close(resumed.network.state_dict()[name], value, msg=name)

    def test_epoch_averages_cover_the_whole_epoch(self, tmp_path, packed_dir, caplog):
        ds = PackedDataset(packed_dir)
        cfg = _cfg(tmp_path, **{**self._TRAINING, "epochs": 1})

        def epoch_line():
            line = [m for m in caplog.messages if m.startswith("Epoch 1/1")][-1]
            return line.split("lr=")[0]  # drop the timing

        with caplog.at_level(logging.INFO):
            torch.manual_seed(0)
            BonanzaTrainer(cfg).train(ds)
            expected = epoch_line()
            resumed = BonanzaTrainer(cfg)
            resumed.resume_from(str(tmp_path / "bonanza_step_00000002.pt"))
            resumed.train(ds)
        assert epoch_line() == expected
        assert sum(m.startswith("Epoch 1/1") for m in caplog.messages) == 2

    def test_different_dataset_is_refused(self, tmp_path, packed_dir):
        ds = PackedDataset(packed_dir)
        BonanzaTrainer(_cfg(tmp_path, **self._TRAINING)).train(ds)
        resumed = BonanzaTrainer(_cfg(tmp_path, **self._TRAINING))
        resumed.resume_from(str(tmp_path / "bonanza_step_00000002.pt"))
        with pytest.raises(ValueError, match="same data and validation split"):
            resumed.train(PackedDataset(packed_dir, shard_ids=[0, 1]))

    def test_old_step_checkpoint_continues_at_next_epoch(self, tmp_path, packed_dir):
        ds = PackedDataset(packed_dir)
        BonanzaTrainer(_cfg(tmp_path, **self._TRAINING)).train(ds)
        path = tmp_path / "bonanza_step_00000002.pt"
        ckpt = torch.load(path, weights_only=True)
        del ckpt["epoch_progress"], ckpt["shuffle_seed"]
        torch.save(ckpt, path)
        resumed = BonanzaTrainer(_cfg(tmp_path, **self._TRAINING))
        resumed.resume_from(str(path))
        assert resumed.start_epoch == 2
        resumed.train(ds)  # must not raise

    def test_streaming_checkpoint_continues_at_next_epoch(self, tmp_path):
        ds = StreamingSupervisedDataset(_write_games(tmp_path, 3), buffer_size=4)
        cfg = _cfg(tmp_path / "ckpt", epochs=2, save_every_steps=1)
        BonanzaTrainer(cfg).train(ds)
        resumed = BonanzaTrainer(cfg)
        resumed.resume_from(str(tmp_path / "ckpt" / "bonanza_step_00000001.pt"))
        assert resumed.start_epoch == 2
        resumed.train(ds)  # must not raise


# ---------------------------------------------------------------------------
# Mixed precision
# ---------------------------------------------------------------------------


class TestAmp:
    def test_amp_disabled_on_cpu_with_warning(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with caplog.at_level(logging.WARNING):
            trainer = BonanzaTrainer(_cfg(tmp_path, amp=True))
        assert trainer.amp is False
        assert not trainer.scaler.is_enabled()
        assert "amp requested" in caplog.text

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_amp_training_on_cuda(self, tmp_path, packed_dir):
        trainer = BonanzaTrainer(_cfg(tmp_path, amp=True))
        assert trainer.amp is True
        before = [p.detach().clone() for p in trainer.network.parameters()]
        trainer.train(PackedDataset(packed_dir))
        assert any(not torch.equal(a, b) for a, b in zip(before, trainer.network.parameters()))
        assert all(torch.isfinite(p).all() for p in trainer.network.parameters())
        ckpt = torch.load(tmp_path / "bonanza_epoch_0002.pt", weights_only=True)
        assert "scaler_state_dict" in ckpt

        resumed = BonanzaTrainer(_cfg(tmp_path, amp=True, epochs=3))
        resumed.resume_from(str(tmp_path / "bonanza_epoch_0002.pt"))
        assert resumed.scaler.get_scale() == trainer.scaler.get_scale()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_evaluate_metrics_and_no_side_effects(self, tmp_path, packed_dir):
        ds = PackedDataset(packed_dir)
        trainer = BonanzaTrainer(_cfg(tmp_path))
        trainer.network.train()
        before = {k: v.clone() for k, v in trainer.network.state_dict().items()}

        m = trainer.evaluate(ds)

        assert m["samples"] == len(ds)
        assert 0.0 <= m["accuracy"] <= 1.0
        assert m["loss"] == pytest.approx(m["policy_loss"] + 0.5 * m["value_loss"], rel=1e-4)
        assert trainer.network.training  # mode restored
        after = trainer.network.state_dict()
        # BatchNorm running stats must not move in eval mode.
        assert all(torch.equal(before[k], after[k]) for k in before)

    def test_evaluate_is_sample_weighted(self, tmp_path, packed_dir):
        # Batch sizes that do not divide the dataset must give the same
        # answer, because the last partial batch is weighted by its size.
        ds = PackedDataset(packed_dir)
        trainer = BonanzaTrainer(_cfg(tmp_path))
        trainer.batch_size = len(ds)
        whole = trainer.evaluate(ds)
        trainer.batch_size = 3
        chunked = trainer.evaluate(ds)
        for k in ("loss", "policy_loss", "value_loss", "accuracy"):
            assert chunked[k] == pytest.approx(whole[k], rel=1e-4, abs=1e-6)

    def test_best_checkpoint_and_metrics_saved(self, tmp_path, packed_dir):
        train_ds, val_ds = PackedDataset(packed_dir).split(0.34, seed=0)
        trainer = BonanzaTrainer(_cfg(tmp_path, epochs=3))
        trainer.train(train_ds, val_dataset=val_ds)

        best = torch.load(tmp_path / "bonanza_best.pt", weights_only=False)
        assert best["val_metrics"]["samples"] == len(val_ds)
        assert best["val_metrics"]["loss"] == pytest.approx(trainer.best_val_loss)
        epoch3 = torch.load(tmp_path / "bonanza_epoch_0003.pt", weights_only=False)
        assert "val_metrics" in epoch3
        assert epoch3["best_val_loss"] == pytest.approx(trainer.best_val_loss)

    def test_no_val_dataset_means_no_best_file(self, tmp_path, packed_dir):
        BonanzaTrainer(_cfg(tmp_path)).train(PackedDataset(packed_dir))
        assert not (tmp_path / "bonanza_best.pt").exists()

    def test_best_val_loss_restored_on_resume(self, tmp_path, packed_dir):
        train_ds, val_ds = PackedDataset(packed_dir).split(0.34)
        trainer = BonanzaTrainer(_cfg(tmp_path, epochs=1))
        trainer.train(train_ds, val_dataset=val_ds)
        resumed = BonanzaTrainer(_cfg(tmp_path, epochs=2))
        resumed.resume_from(str(tmp_path / "bonanza_epoch_0001.pt"))
        assert resumed.best_val_loss == pytest.approx(trainer.best_val_loss)


class _WithEval:
    """A packed dataset whose batches all carry the given evaluation."""

    collate_fn = staticmethod(PackedDataset.collate_fn)

    def __init__(self, ds, evaluation):
        self.ds, self.evaluation = ds, evaluation

    def __len__(self):
        return len(self.ds)

    def __getitems__(self, indices):
        batch = self.ds.__getitems__(indices)
        if self.evaluation is None:
            batch.pop("eval", None)
        else:
            batch["eval"] = torch.full((len(indices),), float(self.evaluation))
        return batch


class TestEvalWeight:
    def test_blend_values(self):
        result = torch.tensor([1.0, 1.0, -1.0, 0.0])
        ev = torch.tensor([0.0, -400.0, 400.0, 100000.0])
        p = 1 / (1 + math.exp(-1))          # win probability at eval = 400
        got = blend_value_target(result, ev, 0.5)
        want = [0.5, 0.5 - 0.5 * (2 * p - 1), -0.5 + 0.5 * (2 * p - 1), 0.5]
        assert got.tolist() == pytest.approx(want, abs=1e-6)

    def test_missing_evaluations_keep_the_result(self):
        result = torch.tensor([1.0, -1.0])
        assert blend_value_target(result, torch.tensor([math.nan, MISSING]), 1.0).tolist() == [1.0, -1.0]
        # Datasets that read CSA files directly deliver integers.
        assert blend_value_target(result, torch.tensor([MISSING, MISSING]), 0.5).tolist() == [1.0, -1.0]

    @pytest.mark.parametrize("weight", [-0.1, 1.1])
    def test_out_of_range_weight_raises(self, tmp_path, weight):
        with pytest.raises(ValueError, match="eval_weight"):
            BonanzaTrainer(_cfg(tmp_path, eval_weight=weight))

    def test_value_loss_uses_the_mixed_target(self, tmp_path, packed_dir):
        # Weight 1 and a huge evaluation make every target exactly +1.
        ds = _WithEval(PackedDataset(packed_dir), 1e6)
        trainer = BonanzaTrainer(_cfg(tmp_path))
        trainer.network.eval()
        batch = ds.__getitems__(list(range(len(ds))))
        with torch.no_grad():
            _, value = trainer.network(batch["input"].to(trainer.device))
            value_loss = trainer._forward_losses(batch, eval_weight=1.0)[2]
        assert value_loss.item() == pytest.approx(((value - 1) ** 2).mean().item(), rel=1e-4)

    def test_training_uses_it_and_validation_does_not(self, tmp_path, packed_dir):
        ds = _WithEval(PackedDataset(packed_dir), 1e6)
        runs = {}
        for weight in (0.0, 1.0):
            torch.manual_seed(0)
            trainer = BonanzaTrainer(_cfg(tmp_path, eval_weight=weight))
            before = trainer.evaluate(ds)["value_loss"]
            trainer.train(ds)
            runs[weight] = before, trainer.network.state_dict()["value_fc2.weight"].clone()
        assert runs[0.0][0] == runs[1.0][0]                   # same validation target
        assert not torch.equal(runs[0.0][1], runs[1.0][1])    # different training target

    def test_dataset_without_evaluations(self, tmp_path, packed_dir):
        ds = _WithEval(PackedDataset(packed_dir), None)
        BonanzaTrainer(_cfg(tmp_path)).train(ds)              # fine when unused
        with pytest.raises(ValueError, match="upgrade_packed"):
            BonanzaTrainer(_cfg(tmp_path, eval_weight=0.5)).train(ds)


class TestDistill:
    @pytest.fixture
    def teacher(self, tmp_path):
        """A network of another size than the student."""
        net = AlphaZeroNetwork(num_blocks=2, num_filters=16, value_head_hidden=8)
        path = tmp_path / "teacher.pt"
        torch.save({"model_state_dict": net.state_dict()}, path)
        return str(path)

    def _trainer(self, tmp_path, teacher, weight, **training):
        return BonanzaTrainer(_cfg(
            tmp_path / "ckpt", distill={"teacher": teacher, "weight": weight}, **training,
        ))

    def _batch(self, packed_dir):
        ds = PackedDataset(packed_dir)
        return ds.__getitems__(list(range(4)))

    def test_losses_match_the_formula(self, tmp_path, packed_dir, teacher):
        batch = self._batch(packed_dir)
        trainer = self._trainer(tmp_path, teacher, 0.7)
        trainer.network.eval()
        with torch.no_grad():
            hard = trainer._forward_losses(batch)
            mixed = trainer._forward_losses(batch, distill_weight=0.7)
            inputs = batch["input"].to(trainer.device)
            masks = batch["legal_mask"].to(trainer.device)
            logits, value = trainer.network(inputs)
            t_logits, t_value = trainer.teacher(inputs)
        soft = torch.stack([      # one position at a time, legal moves only
            -(t[m].softmax(0) * s[m].log_softmax(0)).sum()
            for t, s, m in zip(t_logits, logits, masks)
        ]).mean()
        assert mixed[1].item() == pytest.approx(0.3 * hard[1].item() + 0.7 * soft.item(), rel=1e-4)
        target = 0.3 * batch["value_target"].to(trainer.device) + 0.7 * t_value.squeeze(-1)
        assert mixed[2].item() == pytest.approx(((value.squeeze(-1) - target) ** 2).mean().item(), rel=1e-4)

    def test_teacher_is_frozen_and_not_saved(self, tmp_path, packed_dir, teacher):
        trainer = self._trainer(tmp_path, teacher, 0.7)
        trainer.train(PackedDataset(packed_dir))
        saved = torch.load(teacher, weights_only=True)["model_state_dict"]
        # Includes the BatchNorm statistics, which change in training mode.
        for name, value in trainer.teacher.state_dict().items():
            assert torch.equal(value.cpu(), saved[name]), name
        ckpt = torch.load(tmp_path / "ckpt" / "bonanza_epoch_0002.pt", weights_only=True)
        assert ckpt["model_state_dict"].keys() == trainer.network.state_dict().keys()
        # The checkpoint holds the student's size, not the teacher's.
        assert architecture_from_state_dict(ckpt["model_state_dict"])["num_filters"] == 8

    def test_student_moves_towards_the_teacher(self, tmp_path, packed_dir, teacher):
        batch = self._batch(packed_dir)
        trainer = self._trainer(tmp_path, teacher, 1.0, epochs=15, lr=1e-2)
        trainer.network.eval()
        before = trainer._forward_losses(batch, distill_weight=1.0)[1].item()
        trainer.train(PackedDataset(packed_dir))
        trainer.network.eval()
        assert trainer._forward_losses(batch, distill_weight=1.0)[1].item() < before

    def test_validation_ignores_the_teacher(self, tmp_path, packed_dir, teacher):
        ds = PackedDataset(packed_dir)
        trainer = self._trainer(tmp_path, teacher, 0.7)
        plain = BonanzaTrainer(_cfg(tmp_path / "plain"))
        plain.network.load_state_dict(trainer.network.state_dict())
        assert trainer.evaluate(ds) == pytest.approx(plain.evaluate(ds))

    @pytest.mark.parametrize("weight", [-0.1, 1.5])
    def test_bad_weight(self, tmp_path, teacher, weight):
        with pytest.raises(ValueError, match="distill.weight"):
            self._trainer(tmp_path, teacher, weight)


def test_log_every_steps(tmp_path, packed_dir, caplog):
    ds = PackedDataset(packed_dir)
    with caplog.at_level(logging.INFO, logger="shogi_dojo.bonanza.trainer"):
        BonanzaTrainer(_cfg(tmp_path, epochs=1, batch_size=2, log_every_steps=2)).train(ds)
    step_lines = [r.getMessage() for r in caplog.records if r.getMessage().lstrip().startswith("step ")]
    assert len(step_lines) == math.ceil(len(ds) / 2) // 2
    assert "lr=" in step_lines[0] and "samples/s" in step_lines[0]


# ---------------------------------------------------------------------------
# PackedDataset.split
# ---------------------------------------------------------------------------


class TestSplit:
    def test_disjoint_cover_and_deterministic(self, packed_dir):
        full = PackedDataset(packed_dir)
        train, val = full.split(0.34, seed=0)
        assert set(train.shard_ids).isdisjoint(val.shard_ids)
        assert sorted(train.shard_ids + val.shard_ids) == full.shard_ids
        assert len(train) + len(val) == len(full)
        assert val.num_shards == 2  # round(0.34 × 6)
        assert full.split(0.34, seed=0)[1].shard_ids == val.shard_ids

    def test_seed_changes_the_split(self, packed_dir):
        full = PackedDataset(packed_dir)
        splits = {tuple(full.split(0.5, seed=s)[1].shard_ids) for s in range(10)}
        assert len(splits) > 1

    def test_at_least_one_shard_each_side(self, packed_dir):
        full = PackedDataset(packed_dir)
        assert full.split(0.01)[1].num_shards == 1
        assert full.split(0.99)[0].num_shards == 1

    def test_bad_arguments(self, tmp_path, packed_dir):
        with pytest.raises(ValueError):
            PackedDataset(packed_dir).split(0.0)
        with pytest.raises(ValueError):
            PackedDataset(packed_dir).split(1.0)
        one = tmp_path / "one"
        preprocess_csa_files(_write_games(tmp_path, 1), one)
        with pytest.raises(ValueError, match="at least 2 shards"):
            PackedDataset(one).split(0.5)

    def test_shard_ids_subset(self, packed_dir):
        sub = PackedDataset(packed_dir, shard_ids=[1, 4])
        assert sub.shard_ids == [1, 4]
        assert len(sub) == len(PackedDataset(packed_dir, [1])) + len(PackedDataset(packed_dir, [4]))


# ---------------------------------------------------------------------------
# CLI and shipped config
# ---------------------------------------------------------------------------


class TestInitFrom:
    @pytest.fixture
    def trained(self, tmp_path, packed_dir):
        """A checkpoint from a finished run."""
        BonanzaTrainer(_cfg(tmp_path / "old")).train(PackedDataset(packed_dir))
        return tmp_path / "old" / "bonanza_epoch_0002.pt"

    def test_loads_weights_but_starts_a_new_run(self, tmp_path, trained):
        trainer = BonanzaTrainer(_cfg(tmp_path / "new"))
        trainer.init_from(str(trained))
        saved = torch.load(trained, weights_only=True)["model_state_dict"]
        for key, value in trainer.network.state_dict().items():
            assert torch.equal(value.cpu(), saved[key].cpu())
        assert (trainer.start_epoch, trainer.global_step) == (1, 0)
        assert trainer.optimizer.state_dict()["state"] == {}

    def test_weights_only_file_is_enough(self, tmp_path, trained):
        """bonanza_best_weights.pt has no optimizer state."""
        weights = torch.load(trained, weights_only=True)["model_state_dict"]
        slim = tmp_path / "slim.pt"
        torch.save({"model_state_dict": weights}, slim)
        BonanzaTrainer(_cfg(tmp_path / "new")).init_from(str(slim))

    def test_other_network_size_is_refused(self, tmp_path, trained):
        cfg = _cfg(tmp_path / "new")
        cfg["model"]["num_filters"] = 16
        with pytest.raises(ValueError, match="'num_filters': 8.*'num_filters': 16"):
            BonanzaTrainer(cfg).init_from(str(trained))

    def test_validates_before_training(self, tmp_path, packed_dir, trained, caplog):
        train, val = PackedDataset(packed_dir).split(0.34)
        trainer = BonanzaTrainer(_cfg(tmp_path / "new"))
        trainer.init_from(str(trained))
        before = trainer.evaluate(val)["loss"]
        with caplog.at_level(logging.INFO):
            trainer.train(train, val_dataset=val)
        first = next(m for m in caplog.messages if "validation" in m)
        assert first.startswith(f"  validation before training  loss={before:.4f}")

    def test_no_best_checkpoint_without_improvement(self, tmp_path, packed_dir, trained):
        train, val = PackedDataset(packed_dir).split(0.34)
        # A huge learning rate reliably ruins the network.
        trainer = BonanzaTrainer(_cfg(tmp_path / "new", lr=10.0))
        trainer.init_from(str(trained))
        before = trainer.evaluate(val)["loss"]
        trainer.train(train, val_dataset=val)
        assert trainer.best_val_loss == pytest.approx(before)
        assert not (tmp_path / "new" / "bonanza_best.pt").exists()
        assert (tmp_path / "new" / "bonanza_epoch_0002.pt").exists()


class TestCliAndConfig:
    def _run(self, monkeypatch, argv):
        sys.path.insert(0, _REPO_ROOT)
        import train_bonanza
        monkeypatch.setattr(sys, "argv", ["train_bonanza.py", *argv])
        train_bonanza.main()

    def test_val_fraction_trains_and_saves_best(self, tmp_path, packed_dir, monkeypatch):
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(_cfg(tmp_path / "ckpt")))
        self._run(monkeypatch, [
            "--config", str(cfg_path), "--packed", str(packed_dir), "--val-fraction", "0.34",
        ])
        assert (tmp_path / "ckpt" / "bonanza_best.pt").exists()

    def test_val_fraction_requires_packed(self, tmp_path, monkeypatch):
        files = _write_games(tmp_path, 1)
        with pytest.raises(SystemExit):
            self._run(monkeypatch, ["--data", *files, "--val-fraction", "0.1"])

    def test_v2_config_constructs(self, tmp_path):
        with open(f"{_REPO_ROOT}/configs/bonanza/v2.yaml") as f:
            cfg = yaml.safe_load(f)
        cfg["training"]["checkpoint_dir"] = str(tmp_path)
        trainer = BonanzaTrainer(cfg)
        assert type(trainer.optimizer) is torch.optim.AdamW
        assert trainer.lr_schedule_cfg["type"] == "cosine"
        n_params = sum(p.numel() for p in trainer.network.parameters())
        assert 2_500_000 < n_params < 4_000_000

    def test_v3_config_is_v2_with_a_larger_network(self, tmp_path):
        """v3 changes only the network size, so v2 and v3 stay comparable."""
        configs = {}
        for name in ("v2", "v3"):
            with open(f"{_REPO_ROOT}/configs/bonanza/{name}.yaml") as f:
                configs[name] = yaml.safe_load(f)
        v2, v3 = configs["v2"], configs["v3"]

        # Separate folders, or a v3 run would overwrite v2's checkpoints.
        assert v2["training"].pop("checkpoint_dir") != v3["training"].pop("checkpoint_dir")
        assert v2["training"] == v3["training"]

        v3["training"]["checkpoint_dir"] = str(tmp_path)
        trainer = BonanzaTrainer(v3)
        n_params = sum(p.numel() for p in trainer.network.parameters())
        assert 9_500_000 < n_params < 10_500_000

    def test_v3_finetune_config_fits_v3(self):
        """Same network as v3, gentler steps, and its own checkpoint folder."""
        configs = {}
        for name in ("v3", "v3_finetune"):
            with open(f"{_REPO_ROOT}/configs/bonanza/{name}.yaml") as f:
                configs[name] = yaml.safe_load(f)
        v3, tune = configs["v3"], configs["v3_finetune"]
        assert tune["model"] == v3["model"]
        assert tune["training"]["lr"] < v3["training"]["lr"]
        assert tune["training"]["checkpoint_dir"] != v3["training"]["checkpoint_dir"]

    def test_v2_distill_config_fits_v2(self):
        configs = {}
        for name in ("v2", "v2_distill"):
            with open(f"{_REPO_ROOT}/configs/bonanza/{name}.yaml") as f:
                configs[name] = yaml.safe_load(f)
        v2, distill = configs["v2"], configs["v2_distill"]
        assert distill["model"] == v2["model"]
        assert distill["training"]["checkpoint_dir"] != v2["training"]["checkpoint_dir"]
        assert 0 < distill["training"]["distill"]["weight"] <= 1

    def test_init_from_flag(self, tmp_path, packed_dir, monkeypatch):
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(_cfg(tmp_path / "old")))
        data = ["--config", str(cfg_path), "--packed", str(packed_dir)]
        self._run(monkeypatch, data)
        old = str(tmp_path / "old" / "bonanza_epoch_0002.pt")

        # lr 0: the new run must end with exactly the weights it started from.
        cfg_path.write_text(yaml.safe_dump(_cfg(tmp_path / "new", lr=0.0, epochs=1)))
        self._run(monkeypatch, [*data, "--init-from", old])
        new = torch.load(tmp_path / "new" / "bonanza_epoch_0001.pt", weights_only=True)
        for name, value in torch.load(old, weights_only=True)["model_state_dict"].items():
            if "running" not in name and "num_batches" not in name:   # BatchNorm statistics
                assert torch.equal(new["model_state_dict"][name], value), name

        with pytest.raises(SystemExit):      # the two ways to start exclude each other
            self._run(monkeypatch, [*data, "--init-from", old, "--resume", old])
