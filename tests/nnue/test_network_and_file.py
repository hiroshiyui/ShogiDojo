"""The model, its integer form, and the nn.bin file."""

import struct

import numpy as np
import pytest
import torch

from shogi_dojo.nnue.features import active_features
from shogi_dojo.nnue.model import FV_SCALE, SCORE_UNIT, NnueModel, training_loss
from shogi_dojo.nnue.native import decode_records
from shogi_dojo.nnue.nnue_file import from_model, read_nnue, to_model, write_nnue
from shogi_dojo.nnue.packed_sfen import position_from_board

from .positions import make_records, random_boards


@pytest.fixture(scope="module")
def boards():
    return random_boards(40, seed=2)


@pytest.fixture(scope="module")
def decoded(boards):
    pieces, kings, _, _ = decode_records(make_records(boards).view(np.uint8))
    return pieces, kings


def _model(feature_set):
    torch.manual_seed(0)
    model = NnueModel(feature_set)
    with torch.no_grad():
        model.transformer.weight.uniform_(-0.07, 0.07)
    model.clip_weights()
    return model


@pytest.mark.parametrize("feature_set", ["kp", "halfkp"])
def test_forward_uses_the_documented_features(feature_set, boards, decoded):
    """Compute the first layer from features.py and compare the final score."""
    model = _model(feature_set)
    weights = model.transformer_weights()
    halves = []
    for board in boards:
        position = position_from_board(board)
        for view in (board.turn, 1 - board.turn):
            active = active_features(position, view, feature_set)
            halves.append((weights[active].sum(0) + model.transformer_bias).clamp(0, 1))
    x = torch.stack(halves).view(len(boards), -1)
    x = model.hidden2(model.hidden1(x).clamp(0, 1)).clamp(0, 1)
    expected = model.output(x)[:, 0]
    actual = model(*map(torch.from_numpy, decoded))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("feature_set", ["kp", "halfkp"])
def test_integer_network_is_close_to_the_model(feature_set, decoded):
    model = _model(feature_set)
    exact = from_model(model).evaluate_raw(*decoded) / FV_SCALE
    decimal = model(*map(torch.from_numpy, decoded)).detach().numpy() * SCORE_UNIT
    assert np.abs(exact - decimal).max() < 40
    assert np.std(decimal) > 0


@pytest.mark.parametrize("feature_set, size, file_hash", [
    ("halfkp", 64_217_066, 0x3E5AA6EE),  # as in Suisho5's own nn.bin
    ("kp", None, None),
])
def test_file_round_trip(feature_set, size, file_hash, tmp_path):
    network = from_model(_model(feature_set))
    path = tmp_path / "nn.bin"
    write_nnue(network, path)
    if size:
        assert path.stat().st_size == size
        assert struct.unpack_from("<I", path.read_bytes(), 4)[0] == file_hash
    again = read_nnue(path)
    assert again.feature_set == feature_set
    np.testing.assert_array_equal(again.transformer_weights, network.transformer_weights)
    for old, new in zip(network.layers, again.layers):
        np.testing.assert_array_equal(old[0], new[0])
        np.testing.assert_array_equal(old[1], new[1])
    back = from_model(to_model(again))
    np.testing.assert_array_equal(back.transformer_weights, network.transformer_weights)
    np.testing.assert_array_equal(back.layers[2][1], network.layers[2][1])


def test_read_rejects_other_files(tmp_path):
    path = tmp_path / "nn.bin"
    write_nnue(from_model(_model("kp")), path)
    data = bytearray(path.read_bytes())
    path.write_bytes(data + b"x")
    with pytest.raises(ValueError, match="extra data"):
        read_nnue(path)
    data[4] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="unsupported network shape"):
        read_nnue(path)


def test_clip_weights_keeps_them_in_8_bits():
    model = NnueModel("kp")
    with torch.no_grad():
        for layer in (model.hidden1, model.hidden2, model.output):
            layer.weight.fill_(100.0)
    model.clip_weights()
    for _, weights in from_model(model).layers:
        assert weights.max() == 127


def test_loss_mixes_score_and_result():
    output = torch.zeros(1)  # predicts a 50% winning chance
    even, won = torch.zeros(1), torch.ones(1)
    assert training_loss(output, even, won, 0.0, 600).item() == 0
    assert training_loss(output, even, won, 1.0, 600).item() == pytest.approx(0.25)
    assert training_loss(output, even, won, 0.2, 600).item() == pytest.approx(0.01)
    # An output of 1.0 stands for a score of 600.
    assert training_loss(torch.ones(1), torch.tensor([600]), won, 0.0, 600).item() \
        == pytest.approx(0, abs=1e-9)
