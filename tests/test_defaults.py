"""The 1D sightlines, the cube, and the JAX port share one default mean flux."""

import ast
import inspect
from pathlib import Path

from make_full_physics_plots import run_cube
from p1d.fgpa_field import SkewerConfig

ROOT = Path(__file__).resolve().parents[1]


def _jax_default():
    # Read the source so the check also runs where JAX is not installed.
    tree = ast.parse((ROOT / "p1d_jax" / "fgpa_field.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "target_mean_flux":
            return ast.literal_eval(node.value)
    raise AssertionError("target_mean_flux default not found")


def test_default_mean_flux_is_shared():
    assert SkewerConfig().target_mean_flux == 0.696
    assert inspect.signature(run_cube).parameters["mean_flux"].default == 0.696
    assert _jax_default() == 0.696
