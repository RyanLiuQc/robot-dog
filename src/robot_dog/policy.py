"""Low-latency CPU ONNX policy runner and clean MLP exporter.

IMPORTANT: This module MUST NOT import ``mujoco``. ``onnx`` is imported lazily
only inside ``export_mlp_to_onnx`` so runtime inference depends strictly on
``onnxruntime`` and ``numpy``.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort

from robot_dog.config import (
    ACTION_CLIP,
    ACTION_DIM,
    ACTION_SCALE,
    DEFAULT_JOINT_ANGLES,
    MAX_OBS_HISTORY_LEN,
    OBS_DIM,
)

_DEFAULT_Q = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64)
ActivationKind = Literal["tanh", "relu", "elu"]
OutputActivationKind = Literal["none", "tanh"]


@dataclass(frozen=True)
class PolicyMetrics:
    """Latency summary for ONNX policy inference."""

    inferences: int
    mean_ms: float
    p95_ms: float
    p99_ms: float


def action_to_target_pos(
    action: np.ndarray,
    *,
    action_scale: float = ACTION_SCALE,
    action_clip: float = ACTION_CLIP,
) -> tuple[float, ...]:
    """Convert a raw/normalized policy action vector into Go2 target joint angles."""
    if (
        isinstance(action_scale, bool)
        or not isinstance(action_scale, (int, float))
        or not math.isfinite(action_scale)
        or action_scale <= 0.0
    ):
        raise ValueError(f"action_scale must be finite and > 0, got {action_scale!r}")
    if (
        isinstance(action_clip, bool)
        or not isinstance(action_clip, (int, float))
        or not math.isfinite(action_clip)
        or action_clip <= 0.0
    ):
        raise ValueError(f"action_clip must be finite and > 0, got {action_clip!r}")
    arr = np.asarray(action, dtype=np.float64)
    if arr.shape != (ACTION_DIM,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"action must be shape ({ACTION_DIM},) finite")
    clipped = np.clip(arr, -float(action_clip), float(action_clip))
    targets = _DEFAULT_Q + float(action_scale) * clipped
    return tuple(float(v) for v in targets)


class OnnxPolicy:
    """CPU-only ONNX Runtime policy wrapper with strict shape/finite validation."""

    def __init__(self, model_path: Path | str) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX policy file not found: {path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._model_path = path
        self._session = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(
                f"Expected 1 input and 1 output, got {len(inputs)} inputs "
                f"and {len(outputs)} outputs"
            )

        if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
            raise ValueError(
                f"Expected float32 ONNX tensors, got input={inputs[0].type!r}, "
                f"output={outputs[0].type!r}"
            )
        in_shape = inputs[0].shape
        out_shape = outputs[0].shape
        valid_in_batch = in_shape[0] in (1, None) or isinstance(in_shape[0], str)
        valid_out_batch = out_shape[0] in (1, None) or isinstance(out_shape[0], str)
        in_dim = in_shape[1] if len(in_shape) == 2 else None
        valid_in_dim = (
            not isinstance(in_dim, bool)
            and isinstance(in_dim, int)
            and in_dim >= OBS_DIM
            and in_dim % OBS_DIM == 0
            and 1 <= (in_dim // OBS_DIM) <= MAX_OBS_HISTORY_LEN
        )
        if len(in_shape) != 2 or not valid_in_batch or not valid_in_dim:
            raise ValueError(
                f"Expected input shape [1|dynamic, k*{OBS_DIM}] with k in "
                f"[1, {MAX_OBS_HISTORY_LEN}], got {in_shape!r}"
            )
        if len(out_shape) != 2 or not valid_out_batch or out_shape[1] != ACTION_DIM:
            raise ValueError(
                f"Expected output shape [1|dynamic, {ACTION_DIM}], got {out_shape!r}"
            )

        self._obs_dim = int(in_dim)
        self._obs_history_len = self._obs_dim // OBS_DIM
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self._metadata = dict(self._session.get_modelmeta().custom_metadata_map)
        self._action_scale = self._parse_positive_meta("action_scale", ACTION_SCALE)
        self._action_clip = self._parse_positive_meta("action_clip", ACTION_CLIP)
        self._skill = self._metadata.get("skill", "locomotion")
        self._total_inferences = 0
        self._latencies_ms: deque[float] = deque(maxlen=30_000)

    def _parse_positive_meta(self, key: str, default: float) -> float:
        if key not in self._metadata:
            return float(default)
        val = float(self._metadata[key])
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"ONNX metadata {key} must be finite and > 0, got {val!r}")
        return val

    @property
    def action_scale(self) -> float:
        return self._action_scale

    @property
    def action_clip(self) -> float:
        return self._action_clip

    @property
    def skill(self) -> str:
        return self._skill

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def obs_history_len(self) -> int:
        return self._obs_history_len

    @property
    def metadata(self) -> dict[str, str]:
        return dict(self._metadata)

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def inferences(self) -> int:
        return self._total_inferences

    def infer(self, obs: np.ndarray) -> np.ndarray:
        """Run one forward pass on a ``(obs_dim,)`` observation -> clipped ``float32`` action."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape != (self._obs_dim,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"obs must be shape ({self._obs_dim},) finite")

        batch = arr.reshape(1, self._obs_dim)
        t0 = time.perf_counter()
        raw_out = self._session.run([self._output_name], {self._input_name: batch})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        out = np.asarray(raw_out, dtype=np.float32)
        if out.shape != (1, ACTION_DIM) or not np.all(np.isfinite(out)):
            is_fin = bool(np.all(np.isfinite(out)))
            raise ValueError(
                f"ONNX policy returned invalid output (shape={out.shape}, finite={is_fin})"
            )

        self._total_inferences += 1
        self._latencies_ms.append(elapsed_ms)
        return np.clip(out[0], -self._action_clip, self._action_clip).astype(
            np.float32, copy=False
        )

    def build_metrics(self) -> PolicyMetrics:
        if not self._latencies_ms:
            return PolicyMetrics(
                inferences=self._total_inferences,
                mean_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
            )
        arr = np.asarray(self._latencies_ms, dtype=np.float64)
        return PolicyMetrics(
            inferences=self._total_inferences,
            mean_ms=float(np.mean(arr)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
        )


def export_mlp_to_onnx(
    path: Path | str,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
    activation: ActivationKind = "tanh",
    output_activation: OutputActivationKind = "none",
    output_scale: float = 1.0,
    metadata: Mapping[str, str] | None = None,
    opset: int = 17,
) -> Path:
    """Export a feedforward MLP ``[(weight, bias), ...]`` with ``y = x @ W + b`` to ONNX.

    Optionally fuses observation normalization ``(obs - obs_mean) / obs_std``,
    a final squashing activation (e.g. ``"tanh"`` for Brax
    ``NormalTanhDistribution``), and a scalar output multiplier directly into
    the graph so deployment needs no external stats file.
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    if activation not in ("tanh", "relu", "elu"):
        raise ValueError(f"Unsupported activation {activation!r} (expected tanh, relu, or elu)")
    if output_activation not in ("none", "tanh"):
        raise ValueError(
            f"Unsupported output_activation {output_activation!r} (expected none or tanh)"
        )
    if (
        isinstance(output_scale, bool)
        or not isinstance(output_scale, (int, float))
        or not math.isfinite(output_scale)
        or output_scale <= 0.0
    ):
        raise ValueError(f"output_scale must be finite and > 0, got {output_scale!r}")

    # Lazy import so runtime OnnxPolicy never depends on the onnx package.
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    initializers: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    first_w = np.asarray(layers[0][0], dtype=np.float32)
    if first_w.ndim != 2:
        raise ValueError("Layer 0: expected 2D weight matrix")
    in_dim = int(first_w.shape[0])
    if (
        in_dim < OBS_DIM
        or in_dim % OBS_DIM != 0
        or not (1 <= in_dim // OBS_DIM <= MAX_OBS_HISTORY_LEN)
    ):
        raise ValueError(
            f"Layer 0 input dim ({in_dim}) must be k*{OBS_DIM} with k in "
            f"[1, {MAX_OBS_HISTORY_LEN}]"
        )

    current_name = "obs"
    if (obs_mean is None) != (obs_std is None):
        raise ValueError("obs_mean and obs_std must either both be provided or both be None")
    if obs_mean is not None and obs_std is not None:
        mean = np.asarray(obs_mean, dtype=np.float32)
        std = np.asarray(obs_std, dtype=np.float32)
        if mean.shape != (in_dim,) or std.shape != (in_dim,):
            raise ValueError(f"obs_mean and obs_std must have shape ({in_dim},)")
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0.0)):
            raise ValueError("obs_mean must be finite and obs_std must be finite and > 0")
        initializers.append(numpy_helper.from_array(mean, name="obs_mean"))
        initializers.append(numpy_helper.from_array(std, name="obs_std"))
        nodes.append(helper.make_node("Sub", [current_name, "obs_mean"], ["obs_centered"]))
        nodes.append(helper.make_node("Div", ["obs_centered", "obs_std"], ["obs_norm"]))
        current_name = "obs_norm"

    expected_in = in_dim
    act_op = {"tanh": "Tanh", "relu": "Relu", "elu": "Elu"}[activation]
    for idx, (w_raw, b_raw) in enumerate(layers):
        w = np.asarray(w_raw, dtype=np.float32)
        b = np.asarray(b_raw, dtype=np.float32)
        if w.ndim != 2 or b.ndim != 1:
            raise ValueError(f"Layer {idx}: expected 2D weight and 1D bias")
        if w.shape[0] != expected_in or w.shape[1] != b.shape[0]:
            raise ValueError(
                f"Layer {idx}: shape mismatch W={w.shape}, b={b.shape} (expected in={expected_in})"
            )
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise ValueError(f"Layer {idx}: weights and biases must be finite")

        w_name = f"W{idx}"
        b_name = f"b{idx}"
        initializers.append(numpy_helper.from_array(w, name=w_name))
        initializers.append(numpy_helper.from_array(b, name=b_name))

        is_last = idx == len(layers) - 1
        has_post = output_activation != "none" or not math.isclose(float(output_scale), 1.0)
        matmul_out = f"mm{idx}"
        linear_out = "action" if (is_last and not has_post) else f"lin{idx}"
        nodes.append(helper.make_node("MatMul", [current_name, w_name], [matmul_out]))
        nodes.append(helper.make_node("Add", [matmul_out, b_name], [linear_out]))

        if is_last:
            current_name = linear_out
            if output_activation == "tanh":
                sq_out = "action" if math.isclose(float(output_scale), 1.0) else "action_tanh"
                nodes.append(helper.make_node("Tanh", [current_name], [sq_out]))
                current_name = sq_out
            if not math.isclose(float(output_scale), 1.0):
                scale_arr = np.asarray(output_scale, dtype=np.float32)
                initializers.append(numpy_helper.from_array(scale_arr, name="output_scale"))
                nodes.append(helper.make_node("Mul", [current_name, "output_scale"], ["action"]))
                current_name = "action"
        else:
            act_out = f"act{idx}"
            nodes.append(helper.make_node(act_op, [linear_out], [act_out]))
            current_name = act_out

        expected_in = int(w.shape[1])

    if expected_in != ACTION_DIM:
        raise ValueError(f"Final layer output dim must be {ACTION_DIM}, got {expected_in}")

    graph = helper.make_graph(
        nodes=nodes,
        name="go2_locomotion_mlp",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, in_dim])],
        outputs=[helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, ACTION_DIM])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    if opset <= 20:
        model.ir_version = 9
    if metadata:
        for key in sorted(metadata.keys()):
            entry = model.metadata_props.add()
            entry.key = str(key)
            entry.value = str(metadata[key])
    onnx.checker.check_model(model)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return out_path


def export_standing_onnx(
    path: Path | str,
    *,
    hidden_dims: tuple[int, ...] = (128, 128),
    obs_history_len: int = 1,
    seed: int = 0,
) -> Path:
    """Export a realistic Go2-sized Tanh MLP whose final layer outputs exact zeros.

    Gives authentic CPU inference cost in SITL benchmarks before a trained
    Colab policy is dropped in.
    """
    if not hidden_dims or any(d <= 0 for d in hidden_dims):
        raise ValueError(f"hidden_dims must contain positive ints, got {hidden_dims!r}")
    if (
        isinstance(obs_history_len, bool)
        or not isinstance(obs_history_len, int)
        or not (1 <= obs_history_len <= MAX_OBS_HISTORY_LEN)
    ):
        raise ValueError(
            f"obs_history_len must be an int in [1, {MAX_OBS_HISTORY_LEN}], "
            f"got {obs_history_len!r}"
        )

    rng = np.random.default_rng(seed)
    dims = (OBS_DIM * obs_history_len, *hidden_dims, ACTION_DIM)
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in range(len(dims) - 1):
        in_d, out_d = dims[idx], dims[idx + 1]
        is_last = idx == len(dims) - 2
        if is_last:
            w = np.zeros((in_d, out_d), dtype=np.float32)
            b = np.zeros((out_d,), dtype=np.float32)
        else:
            scale = math.sqrt(2.0 / (in_d + out_d))
            w = rng.normal(0.0, scale, size=(in_d, out_d)).astype(np.float32)
            b = np.zeros((out_d,), dtype=np.float32)
        layers.append((w, b))

    return export_mlp_to_onnx(path, layers, activation="tanh")
