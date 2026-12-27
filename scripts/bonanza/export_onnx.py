#!/usr/bin/env python3
"""Export a Bonanza checkpoint to ONNX format.

ONNX (Open Neural Network Exchange) is a portable model format
supported by many runtimes:

- **ONNX Runtime** — Python, C++, Rust (`ort` crate), JavaScript (web)
- **Apple Core ML** — convert via `coremltools` for iOS deployment
- **TensorFlow Lite** — convert via `tf2onnx` (reverse) for Android
- **NVIDIA TensorRT** — for high-throughput GPU inference

This is the recommended export path for mobile or web deployment of
the Bonanza-trained network (e.g. a Shogi sensei app), since ONNX
Runtime Mobile is ~5 MB versus ~100 MB for libtorch.

Usage:
    python scripts/bonanza/export_onnx.py \\
        --checkpoint checkpoints/bonanza/bonanza_epoch_0050.pt \\
        --output bonanza.onnx

    # If the checkpoint was trained with non-default architecture:
    python scripts/bonanza/export_onnx.py \\
        --checkpoint model.pt --output model.onnx \\
        --num-blocks 8 --num-filters 128

    # Half the file size, for mobile apps. Inputs and outputs stay float32:
    python scripts/bonanza/export_onnx.py \\
        --checkpoint model.pt --output model_f16.onnx --half-precision

If ``onnxruntime`` is installed, the export is round-trip verified
(loaded back and compared against PyTorch outputs). Otherwise that
check is skipped with a notice.
"""

from __future__ import annotations

import argparse
import logging
import os
import warnings

import shogi
import torch

from shogi_dojo.bonanza.constants import NUM_FILES, NUM_RANKS
from shogi_dojo.bonanza.encoding import NUM_INPUT_CHANNELS, encode_position, legal_move_mask
from shogi_dojo.bonanza.network import AlphaZeroNetwork
from shogi_dojo.bonanza.rules import board_to_position, legal_moves_fn, shogi_move_to_move

logger = logging.getLogger(__name__)

# Real positions for checking an exported file, in SFEN (a text format for
# Shogi positions). They cover the opening, both sides to move, promoted
# pieces and pieces in hand.
VERIFICATION_SFENS = (
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
    "8l/1l+R2P3/p2pBG1pp/kps1p4/Nn1P2G2/P1P1P2PP/1PS6/1KSG3+r1/LN2+p3L w Sbgn3p 124",
)


def export_onnx(
    checkpoint_path: str,
    output_path: str,
    *,
    num_blocks: int = 4,
    num_filters: int = 64,
    value_head_hidden: int = 64,
    opset_version: int = 17,
    verify: bool = True,
    half_precision: bool = False,
) -> None:
    """Export the network to ONNX with named I/O and dynamic batch axis.

    Inputs/outputs are named so consumers can reference them by string:

    - Input  ``board``         — ``(B, 45, 9, 9)``
    - Output ``policy_logits`` — ``(B, 139, 9, 9)``
    - Output ``value``         — ``(B, 1)``

    The batch dimension is marked dynamic, so the same .onnx file
    handles single-position evaluation on a phone and large-batch
    evaluation on a server.

    Opset 17 (default) is supported by ONNX Runtime ≥ 1.13 and is a
    safe baseline; bump it if you need newer ops.

    With ``half_precision`` the weights are stored as float16, which halves
    the file size. See :func:`_store_weights_as_float16`.
    """
    net = AlphaZeroNetwork(
        num_blocks=num_blocks,
        num_filters=num_filters,
        value_head_hidden=value_head_hidden,
    )
    ckpt = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    # The legacy exporter pulls ``onnx`` lazily only when emitting the
    # final protobuf, producing a confusing error deep inside torch.
    # Fail early with an actionable message instead.
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires the `onnx` package. Install it with "
            "`pip install -e \".[export]\"` (also pulls onnxruntime for "
            "round-trip verification) or `pip install onnx`."
        ) from exc

    # eval() mode is critical here: BatchNorm switches from "use this
    # batch's stats" to "use the running stats accumulated during
    # training". Without it the exported model would be sensitive to
    # the inference batch size.
    dummy = torch.randn(1, NUM_INPUT_CHANNELS, NUM_RANKS, NUM_FILES)

    # ``dynamo=False`` selects the legacy TorchScript-based ONNX exporter.
    # Recent torch defaults to a new dynamo-based path that requires the
    # extra ``onnxscript`` package and produces graphs that some downstream
    # toolchains (Core ML converter, older ONNX Runtime versions) do not
    # yet handle cleanly. The legacy path only needs ``onnx``, has been
    # the standard for years, and is the safer default for mobile/web
    # deployment. PyTorch 2.9+ emits a DeprecationWarning urging
    # migration; silence it locally since the trade-off is intentional.
    with warnings.catch_warnings():
        # The warning is raised by torch with the call site as its
        # ``module`` attribute, so a module=... filter does not match.
        # Match by message text instead.
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=r".*legacy TorchScript-based ONNX export.*",
        )
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=r".*setup_onnx_logging.*|.*The feature will be removed.*",
        )
        torch.onnx.export(
            net,
            dummy,
            output_path,
            input_names=["board"],
            output_names=["policy_logits", "value"],
            dynamic_axes={
                "board": {0: "batch"},
                "policy_logits": {0: "batch"},
                "value": {0: "batch"},
            },
            opset_version=opset_version,
            dynamo=False,
        )

    if half_precision:
        _store_weights_as_float16(output_path)

    size_kb = os.path.getsize(output_path) / 1024
    logger.info("Exported ONNX: %s (%.1f KB)", output_path, size_kb)
    logger.info(
        "  Input:  board (B, %d, %d, %d)", NUM_INPUT_CHANNELS, NUM_RANKS, NUM_FILES,
    )
    logger.info("  Output: policy_logits (B, 139, 9, 9), value (B, 1)")
    logger.info("  Opset:  %d", opset_version)
    if half_precision:
        logger.info("  Weights: stored as float16, converted to float32 when loaded")

    if verify:
        _verify_round_trip(output_path, net, half_precision=half_precision)


def _store_weights_as_float16(onnx_path: str) -> None:
    """Rewrite an ONNX file so its weights take 2 bytes each instead of 4.

    Only the *storage* changes. Each weight tensor is saved as float16 and
    followed by a ``Cast`` node that turns it back into float32. The network
    still calculates in float32, so:

    - inputs and outputs stay float32, and apps need no changes;
    - it runs on any CPU, with or without float16 support;
    - speed and memory use while running stay about the same. Only the file
      (and the app download) gets smaller.

    The cost is a small rounding of the weights: float16 keeps about 3
    significant decimal digits.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(onnx_path)
    graph = model.graph
    casts, weights = [], []
    for tensor in graph.initializer:  # "initializer" is ONNX's word for a stored weight
        if tensor.data_type != TensorProto.FLOAT:
            weights.append(tensor)  # e.g. integer shapes, which must stay exact
            continue
        values = numpy_helper.to_array(tensor)
        # float16 cannot hold numbers above 65,504; they would become infinity.
        if np.abs(values).max(initial=0.0) > np.finfo(np.float16).max:
            raise ValueError(f"Weight {tensor.name!r} is too large for float16")
        stored_name = f"{tensor.name}_float16"
        weights.append(numpy_helper.from_array(values.astype(np.float16), stored_name))
        # The Cast output takes over the old name, so the rest of the graph
        # does not need to change.
        casts.append(helper.make_node("Cast", [stored_name], [tensor.name], to=TensorProto.FLOAT))

    # ONNX needs nodes in execution order, so the casts go first.
    nodes = casts + list(graph.node)
    del graph.node[:], graph.initializer[:]
    graph.node.extend(nodes)
    graph.initializer.extend(weights)
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)


def _verification_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Encode :data:`VERIFICATION_SFENS` as network inputs.

    Returns:
        ``(boards, legal_mask)`` with shapes ``(B, 45, 9, 9)`` and
        ``(B, 139, 9, 9)``. The mask is True where a move is legal.
    """
    boards, masks = [], []
    for sfen in VERIFICATION_SFENS:
        board = shogi.Board(sfen)
        position = board_to_position(board)
        moves = [shogi_move_to_move(move) for move in legal_moves_fn(board)]
        boards.append(encode_position(position))
        mask = legal_move_mask(moves, position.side_to_move)
        masks.append(mask.reshape(-1, NUM_RANKS, NUM_FILES))
    return torch.stack(boards), torch.stack(masks)


def _verify_round_trip(
    onnx_path: str, net: AlphaZeroNetwork, *, half_precision: bool = False,
) -> None:
    """Load the ONNX file back and compare outputs against PyTorch.

    The comparison uses real positions, not random noise. A trained network
    has never seen noise and answers it with extreme numbers (v3 went down
    to -308), which makes harmless float16 rounding look like a large error.

    Skipped (with an informational log) when ``onnxruntime`` is not
    installed — the export itself only needs ``torch``, so the
    runtime is an optional verification dependency.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        logger.info(
            "  (round-trip verification skipped — `pip install onnxruntime` to enable)",
        )
        return

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    boards, legal_mask = _verification_batch()
    onnx_policy, onnx_value = sess.run(["policy_logits", "value"], {"board": boards.numpy()})

    with torch.no_grad():
        ref_policy, ref_value = (output.numpy() for output in net(boards))

    if half_precision:
        # Compare legal moves only. Players discard the scores of illegal
        # moves, and those are large negative numbers with more rounding.
        onnx_policy = onnx_policy[legal_mask.numpy()]
        ref_policy = ref_policy[legal_mask.numpy()]

    # 1e-4 tolerance: ONNX Runtime and PyTorch use slightly different
    # convolution kernels and floating-point reduction orders, so exact
    # equality is not expected. 1e-4 catches genuine bugs while
    # tolerating those numerics. Rounded float16 weights need more room.
    policy_atol, value_atol = (1e-1, 1e-2) if half_precision else (1e-4, 1e-4)
    if not np.allclose(onnx_policy, ref_policy, atol=policy_atol):
        raise RuntimeError("ONNX policy output diverged from PyTorch")
    if not np.allclose(onnx_value, ref_value, atol=value_atol):
        raise RuntimeError("ONNX value output diverged from PyTorch")
    logger.info(
        "  Round-trip verified: ONNX outputs match PyTorch (atol: policy %g, value %g).",
        policy_atol, value_atol,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Export a Bonanza checkpoint to ONNX.",
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="Path to a .pt checkpoint produced by BonanzaTrainer.",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output path for the ONNX file (.onnx).",
    )
    parser.add_argument(
        "--num-blocks", type=int, default=4,
        help="Number of residual blocks (must match the checkpoint).",
    )
    parser.add_argument(
        "--num-filters", type=int, default=64,
        help="Number of conv filters per block (must match the checkpoint).",
    )
    parser.add_argument(
        "--value-head-hidden", type=int, default=64,
        help="Value head hidden size (must match the checkpoint).",
    )
    parser.add_argument(
        "--opset", type=int, default=17,
        help="ONNX opset version (default: 17, requires ONNX Runtime >= 1.13).",
    )
    parser.add_argument(
        "--no-verify", action="store_true",
        help="Skip the round-trip verification step.",
    )
    parser.add_argument(
        "--half-precision", action="store_true",
        help="Store the weights as float16, which halves the file size. "
             "Inputs, outputs and speed stay the same.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export_onnx(
        args.checkpoint, args.output,
        num_blocks=args.num_blocks,
        num_filters=args.num_filters,
        value_head_hidden=args.value_head_hidden,
        opset_version=args.opset,
        verify=not args.no_verify,
        half_precision=args.half_precision,
    )


if __name__ == "__main__":
    main()
