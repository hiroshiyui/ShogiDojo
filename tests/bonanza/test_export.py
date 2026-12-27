"""Tests for the ONNX export script.

The exporter is tested by:
1. Building a tiny ``AlphaZeroNetwork`` and saving a checkpoint.
2. Running the export function on it.
3. Loading the exported artifact back and comparing outputs against
   the original PyTorch network on a fresh input.

ONNX round-trip checks require ``onnxruntime``; tests that need it
``pytest.importorskip`` so contributors without the optional dep
still get a green test run for the parts that do not need it.
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest
import torch

# Make the scripts/ directory importable so we can call the export
# functions directly (they are not part of the installed package).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "scripts", "bonanza"))

from export_onnx import VERIFICATION_SFENS, _verification_batch, _verify_round_trip, export_onnx  # noqa: E402

from shogi_dojo.bonanza.encoding import NUM_INPUT_CHANNELS  # noqa: E402
from shogi_dojo.bonanza.network import AlphaZeroNetwork  # noqa: E402
from shogi_dojo.bonanza.constants import NUM_FILES, NUM_RANKS  # noqa: E402


# Tiny architecture that keeps tests fast (~milliseconds per export).
TINY = dict(num_blocks=1, num_filters=8, value_head_hidden=8)


def _save_tiny_checkpoint(path: str) -> AlphaZeroNetwork:
    """Build a tiny network, save it as a checkpoint, return the live module."""
    torch.manual_seed(0)
    net = AlphaZeroNetwork(**TINY)
    net.eval()
    torch.save(
        {
            "epoch": 0,
            "global_step": 0,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": {},
        },
        path,
    )
    return net


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------


class TestExportOnnx:
    # ONNX export needs the optional `onnx` package (install via
    # `pip install -e ".[export]"`). The autouse fixture skips every
    # test in this class when it is missing, so the suite stays green
    # for contributors who do not need to run exports themselves.
    @pytest.fixture(autouse=True)
    def _require_onnx(self):
        pytest.importorskip("onnx")

    def test_produces_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "tiny.pt")
            out = os.path.join(tmpdir, "tiny.onnx")
            _save_tiny_checkpoint(ckpt)
            export_onnx(ckpt, out, verify=False, **TINY)
            assert os.path.exists(out)
            assert os.path.getsize(out) > 0

    def test_round_trip_matches_pytorch(self):
        # The export's own --verify path covers this, but we exercise
        # it explicitly here too — and call onnxruntime ourselves so a
        # missing dependency surfaces as a clear skip rather than a
        # silent log line.
        ort = pytest.importorskip("onnxruntime")
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "tiny.pt")
            out = os.path.join(tmpdir, "tiny.onnx")
            net = _save_tiny_checkpoint(ckpt)
            export_onnx(ckpt, out, verify=False, **TINY)

            sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
            x = torch.randn(3, NUM_INPUT_CHANNELS, NUM_RANKS, NUM_FILES)
            onnx_outs = sess.run(None, {"board": x.numpy()})
            with torch.no_grad():
                ref_policy, ref_value = net(x)
            assert np.allclose(onnx_outs[0], ref_policy.numpy(), atol=1e-4)
            assert np.allclose(onnx_outs[1], ref_value.numpy(), atol=1e-4)

    def test_supports_dynamic_batch_size(self):
        ort = pytest.importorskip("onnxruntime")

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "tiny.pt")
            out = os.path.join(tmpdir, "tiny.onnx")
            _save_tiny_checkpoint(ckpt)
            export_onnx(ckpt, out, verify=False, **TINY)

            sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
            for batch in (1, 5, 8):
                x = torch.randn(batch, NUM_INPUT_CHANNELS, NUM_RANKS, NUM_FILES)
                outs = sess.run(None, {"board": x.numpy()})
                assert outs[0].shape == (batch, 139, NUM_RANKS, NUM_FILES)
                assert outs[1].shape == (batch, 1)

    def test_verify_path_is_a_no_op_when_onnxruntime_missing(self, monkeypatch):
        # If onnxruntime is not importable, the verify branch should
        # log and return cleanly rather than raise. Simulate the
        # missing-dep case by hiding the module.
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "onnxruntime":
                raise ImportError("simulated missing onnxruntime")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "tiny.pt")
            out = os.path.join(tmpdir, "tiny.onnx")
            _save_tiny_checkpoint(ckpt)
            # verify=True but onnxruntime "missing" → must not raise.
            export_onnx(ckpt, out, verify=True, **TINY)
            assert os.path.exists(out)

    # --- the check that runs after an export ---

    def test_verification_uses_real_positions(self):
        import shogi

        boards, legal = _verification_batch()
        count = len(VERIFICATION_SFENS)
        assert boards.shape == (count, NUM_INPUT_CHANNELS, NUM_RANKS, NUM_FILES)
        assert legal.shape == (count, 139, NUM_RANKS, NUM_FILES)
        # Encoded boards stay within 0..1; random noise would not.
        assert boards.min() >= 0 and boards.max() <= 1
        for sfen, mask in zip(VERIFICATION_SFENS, legal):
            assert mask.sum() == len(list(shogi.Board(sfen).legal_moves)) > 0
        # Both sides to move are covered.
        assert {sfen.split()[1] for sfen in VERIFICATION_SFENS} == {"b", "w"}

    @pytest.mark.parametrize("half_precision", [False, True])
    @pytest.mark.parametrize("head", ["policy", "value"])
    def test_verification_rejects_a_file_that_differs(self, tmp_path, half_precision, head):
        pytest.importorskip("onnxruntime")
        ckpt, out = str(tmp_path / "tiny.pt"), str(tmp_path / "tiny.onnx")
        net = _save_tiny_checkpoint(ckpt)
        export_onnx(ckpt, out, half_precision=half_precision, **TINY)  # a good file passes

        # Change the network after the export, so the file no longer matches.
        with torch.no_grad():
            for name, weight in net.named_parameters():
                if name.startswith(head):
                    weight.add_(0.5)
        with pytest.raises(RuntimeError, match=f"{head} output diverged"):
            _verify_round_trip(out, net, half_precision=half_precision)

    def test_half_precision_check_ignores_illegal_moves(self, tmp_path, monkeypatch):
        # Large rounding differences on illegal moves must not fail a good
        # file, but the same difference on a legal move must.
        ort = pytest.importorskip("onnxruntime")
        ckpt, out = str(tmp_path / "tiny.pt"), str(tmp_path / "tiny.onnx")
        net = _save_tiny_checkpoint(ckpt)
        export_onnx(ckpt, out, half_precision=True, **TINY)
        _, legal = _verification_batch()
        real_session = ort.InferenceSession

        def session_with_error_at(cells):
            class Session:
                def __init__(self, *args, **kwargs):
                    self._session = real_session(*args, **kwargs)

                def run(self, *args):
                    policy, value = self._session.run(*args)
                    policy = policy.copy()
                    policy[cells.numpy()] += 0.4
                    return policy, value
            return Session

        monkeypatch.setattr(ort, "InferenceSession", session_with_error_at(~legal))
        _verify_round_trip(out, net, half_precision=True)
        monkeypatch.setattr(ort, "InferenceSession", session_with_error_at(legal))
        with pytest.raises(RuntimeError, match="policy output diverged"):
            _verify_round_trip(out, net, half_precision=True)

    # --- half precision (weights stored as float16) ---

    def test_half_precision_shrinks_file_and_keeps_float32_io(self, tmp_path):
        import onnx
        from onnx import TensorProto

        ckpt = str(tmp_path / "tiny.pt")
        full, half = str(tmp_path / "full.onnx"), str(tmp_path / "half.onnx")
        _save_tiny_checkpoint(ckpt)
        export_onnx(ckpt, full, verify=False, **TINY)
        export_onnx(ckpt, half, verify=False, half_precision=True, **TINY)

        def weight_bytes(path):
            return sum(len(t.raw_data) for t in onnx.load(path).graph.initializer
                       if t.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16))

        assert weight_bytes(half) * 2 == weight_bytes(full)
        assert os.path.getsize(half) < os.path.getsize(full)

        # Consumers must not notice a difference: same names, types and shapes.
        a, b = onnx.load(full).graph, onnx.load(half).graph
        assert list(a.input) == list(b.input)
        assert list(a.output) == list(b.output)
        assert b.input[0].type.tensor_type.elem_type == TensorProto.FLOAT

    def test_half_precision_outputs_are_close_to_pytorch(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        import numpy as np

        ckpt, out = str(tmp_path / "tiny.pt"), str(tmp_path / "half.onnx")
        net = _save_tiny_checkpoint(ckpt)
        export_onnx(ckpt, out, half_precision=True, **TINY)  # verify=True must pass too

        sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
        x = torch.randn(3, NUM_INPUT_CHANNELS, NUM_RANKS, NUM_FILES)
        policy, value = sess.run(None, {"board": x.numpy()})
        with torch.no_grad():
            ref_policy, ref_value = net(x)
        assert policy.dtype == value.dtype == np.float32
        assert np.allclose(policy, ref_policy.numpy(), atol=1e-2)
        assert np.allclose(value, ref_value.numpy(), atol=1e-2)

    def test_half_precision_refuses_weights_that_would_overflow(self, tmp_path):
        ckpt = str(tmp_path / "tiny.pt")
        _save_tiny_checkpoint(ckpt)
        data = torch.load(ckpt, weights_only=True)
        name = next(n for n in data["model_state_dict"] if n.startswith("value"))
        data["model_state_dict"][name].fill_(1e6)  # float16 stops at 65,504
        torch.save(data, ckpt)
        with pytest.raises(ValueError, match="too large for float16"):
            export_onnx(ckpt, str(tmp_path / "x.onnx"), half_precision=True, **TINY)

    def test_half_precision_command_line_flag(self, tmp_path, monkeypatch):
        import export_onnx as script

        ckpt = str(tmp_path / "tiny.pt")
        _save_tiny_checkpoint(ckpt)
        sizes = {}
        for flag in ([], ["--half-precision"]):
            out = str(tmp_path / f"net{len(flag)}.onnx")
            monkeypatch.setattr(sys, "argv", [
                "export_onnx.py", "--checkpoint", ckpt, "--output", out,
                "--num-blocks", "1", "--num-filters", "8", "--value-head-hidden", "8", *flag,
            ])
            script.main()
            sizes[len(flag)] = os.path.getsize(out)
        assert sizes[1] < sizes[0]
