"""Static validation tests for Milestone 4 Colab MJX training env and notebook."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = REPO_ROOT / "training" / "go2_mjx_env.py"
COLAB_SCRIPT_PATH = REPO_ROOT / "training" / "train_colab.py"
NB_PATH = REPO_ROOT / "training" / "train_go2_mjx.ipynb"


def _strip_ipython_magics(source: str) -> str:
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            lines.append("pass")
        else:
            lines.append(line)
    return "\n".join(lines)


def _check_robot_dog_imports(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("robot_dog"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(mod, alias.name), (
                    f"Missing symbol {alias.name!r} in module {node.module!r}"
                )


def test_go2_mjx_env_syntax_and_contracts() -> None:
    source = ENV_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ENV_PATH))
    _check_robot_dog_imports(tree)

    assert "configure_mjx_model" in source
    assert "linen.tanh" in source
    assert "policy_hidden_layer_sizes=cfg.hidden_dims" in source
    assert "foot_geom_ids" in source
    assert "floor_geom_id" in source
    # Regression guards for M4 adversarial audit & NaN/throughput hardening:
    assert "self.sys = mjx.put_model" in source
    assert "def sys(" not in source
    assert "self._mjx_model" not in source
    assert "_quat_to_projected_gravity" in source
    assert "geom_condim" in source
    assert "has_nan" in source
    assert "max_grad_norm=1.0" in source
    assert "mjx.forward(self.sys, data)" in source
    assert "jax.lax.scan(_substep, data, ctrl_seq)" in source
    assert "was_reset = " in source
    assert "**state.info" in source
    assert "**state.metrics" in source
    assert "step_idx >= self.episode_length" not in source
    assert "body_inertia" in source


def test_colab_notebook_valid_json_syntax_and_imports() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4

    for idx, cell in enumerate(code_cells):
        raw_src = "".join(cell["source"])
        cleaned = _strip_ipython_magics(raw_src)
        tree = ast.parse(cleaned, filename=f"cell_{idx}.py")
        _check_robot_dog_imports(tree)


def test_train_colab_script_syntax_and_imports() -> None:
    source = COLAB_SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(COLAB_SCRIPT_PATH))
    _check_robot_dog_imports(tree)
    assert "train_go2_ppo" in source
    assert "export_brax_ppo_to_onnx" in source
    assert "COLAB_TRAIN_OK" in source
