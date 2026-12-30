"""Paths, the data reader, the trainer and the command line."""

import numpy as np
import pytest
import torch
import yaml

import train_nnue
from shogi_dojo.nnue.data import PackedSfenReader
from shogi_dojo.nnue.nnue_file import read_nnue
from shogi_dojo.nnue.paths import resolve_data_path, resolve_path
from shogi_dojo.nnue.trainer import NnueTrainer, TrainingConfig, learning_rate_at, validate

from .positions import make_records, random_boards


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data folder with 96 positions whose score follows the piece count."""
    records = np.tile(make_records(random_boards(24, seed=3)), 4)
    records["score"] = np.arange(96)  # numbers the records
    (tmp_path / "set").mkdir()
    records.tofile(tmp_path / "set" / "a.bin")
    monkeypatch.setenv("SHOGIDOJO_DATA_DIR", str(tmp_path))
    return tmp_path


def _config(**changes):
    values = dict(train_data="set/a.bin", train_start=16, val_data="set/a.bin", val_count=16,
                  output_dir="runs/x", batch_size=8, total_positions=160,
                  warmup_positions=16, save_every=80, log_every=40, threads=1)
    return TrainingConfig.from_dict(values | changes)


def test_paths(data_dir, monkeypatch):
    assert resolve_data_path("set/a.bin") == data_dir / "set" / "a.bin"
    assert resolve_path("/somewhere/else").as_posix() == "/somewhere/else"
    with pytest.raises(FileNotFoundError):
        resolve_data_path("set/missing.bin")
    monkeypatch.setenv("SHOGIDOJO_DATA_DIR", str(data_dir / "not-mounted"))
    with pytest.raises(FileNotFoundError, match="not a folder"):
        resolve_path("set")
    monkeypatch.delenv("SHOGIDOJO_DATA_DIR")
    with pytest.raises(RuntimeError, match="SHOGIDOJO_DATA_DIR"):
        resolve_path("set/a.bin")


def test_reader_order_range_and_repeat(data_dir):
    reader = PackedSfenReader("set/a.bin", 10, start=20, count=35)
    assert reader.num_batches == 3  # the last 5 positions are dropped
    seen = torch.cat([b.scores for b in reader.batches()])
    assert seen.tolist() == list(range(20, 50))
    # Batch 4 of an endless run is batch 1 of the second pass.
    batches = reader.batches(first=4, repeat=True)
    assert next(batches).scores[0] == 30
    assert next(batches).scores[0] == 40
    assert next(batches).scores[0] == 20
    batches.close()


def test_reader_rejects_impossible_ranges(data_dir):
    with pytest.raises(ValueError, match="has no"):
        PackedSfenReader("set/a.bin", 8, start=90, count=20)
    with pytest.raises(ValueError, match="do not fill"):
        PackedSfenReader("set/a.bin", 50, count=10)


def test_reader_passes_errors_on(data_dir):
    path = data_dir / "set" / "a.bin"
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="not a valid packed position"):
        list(PackedSfenReader("set/a.bin", 8).batches())


def test_learning_rate_schedule():
    config = _config(total_positions=1000, warmup_positions=100)
    rates = [learning_rate_at(config, p) for p in (0, 50, 100, 550, 1000, 2000)]
    assert rates[0] < rates[1] < rates[2] == config.learning_rate
    assert rates[3] == pytest.approx((config.learning_rate + config.final_learning_rate) / 2)
    assert rates[4] == rates[5] == pytest.approx(config.final_learning_rate)


def test_training_and_validation_must_not_overlap(data_dir):
    with pytest.raises(ValueError, match="overlap"):
        NnueTrainer(_config(train_start=8), "cpu")


def test_unknown_setting_is_an_error():
    with pytest.raises(ValueError, match="batchsize"):
        TrainingConfig.from_dict({"batchsize": 1})


@pytest.mark.parametrize("feature_set", ["kp", "halfkp"])
def test_training_learns_and_writes_networks(data_dir, feature_set):
    trainer = NnueTrainer(_config(feature_set=feature_set, width=32, learning_rate=0.01,
                                  total_positions=400, save_every=400), "cpu")
    first = _train_loss(trainer)
    trainer.train()
    assert _train_loss(trainer) < first
    assert (trainer.output_dir / "best" / "nn.bin").exists()
    assert (trainer.output_dir / "last.pt").exists()


def _train_loss(trainer):
    return validate(trainer.model, trainer.train_reader, "cpu", 0.2, 600)["loss"]


def test_resume_gives_the_same_network(data_dir):
    whole = NnueTrainer(_config(), "cpu")
    whole.train()
    first = NnueTrainer(_config(output_dir="runs/y"), "cpu")
    original = first._validate_and_save

    def save_then_stop():
        original()
        raise KeyboardInterrupt

    first._validate_and_save = save_then_stop
    with pytest.raises(KeyboardInterrupt):
        first.train()
    assert first.positions == 80
    second = NnueTrainer(_config(output_dir="runs/y"), "cpu")
    second.resume(second.output_dir / "last.pt")
    second.train()
    for a, b in zip(whole.model.parameters(), second.model.parameters()):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="batch_size"):
        NnueTrainer(_config(batch_size=4), "cpu").resume(second.output_dir / "last.pt")


def test_command_line(data_dir):
    config = data_dir / "config.yaml"
    config.write_text(yaml.safe_dump(vars(_config())))
    arguments = ["--config", str(config), "--device", "cpu"]
    train_nnue.main([*arguments, "--set", "result_weight=0.5"])
    assert read_nnue(data_dir / "runs" / "x" / "best" / "nn.bin").feature_set == "kp"
    with pytest.raises(SystemExit):  # does not overwrite a finished run
        train_nnue.main(arguments)
    train_nnue.main([*arguments, "--resume"])


@pytest.mark.parametrize("name", ["trial", "kp256", "halfkp256"])
def test_shipped_configs_are_valid_and_portable(name):
    with open(f"configs/nnue/{name}.yaml") as file:
        config = TrainingConfig.from_dict(yaml.safe_load(file))
    for path in (config.train_data, config.val_data, config.output_dir):
        assert not path.startswith("/")
