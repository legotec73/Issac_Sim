# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for the per-env ``omni:scenePartition`` authoring in :class:`InteractiveScene`.

What we measured (mean abs RGB diff between tile_0 and other per-env tiles, in [0, 255]
units, dexsuite Kuka-Allegro Lift at ``env_spacing=0`` with ``rgb128``/``single_camera``):

* RigidObject only (Robot hidden, 25 cm cube):
    partitioning OFF → diff = ~1.8 (rendering noise)
    partitioning ON  → diff = ~13   (clear per-env isolation)
* Articulation only (Object & Table hidden, robot driven by random actions):
    partitioning OFF → diff = ~2.2
    partitioning ON  → diff = ~2.2  (same — *no* per-env isolation)

So today's RTX behavior is: top-level partitioning isolates RigidObjects but does not
isolate Articulations. Steven Bloemer / FSD has the articulation-side fix in flight
(per Nathan Cournia). We pin both behaviors as tests so we'll know the day reality
changes:

* :func:`test_partitioning_isolates_rigid_object` — passes today (top-level works for cubes).
* :func:`test_partitioning_isolates_articulation` — xfails today, will XPASS once the
  RTX articulation path is fixed.

Note on minimal vs dexsuite-baseline scenes: we tried writing standalone scenes (just a
RigidObject cube, no robot anywhere) to reproduce the conclusions without dragging the
full dexsuite stack along. They didn't reproduce — even authoring the partition primvars
correctly, RTX doesn't engage its partition path unless an articulation prim exists in
the stage (visibility doesn't matter, just presence). Because of that gating behavior we
can't actually build a minimal RigidObject-only scene that demonstrates isolation; the
dexsuite-with-Robot-hidden ablation is the smallest configuration that actually probes
top-level partitioning behavior in this Isaac Sim build.
"""

"""Launch Isaac Sim Simulator first."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, enable_cameras=True).app


def _shim_omni_physics_tensors_api() -> None:
    """Alias older Isaac Sim caches' ``omni.physics.tensors.impl.api`` as ``omni.physics.tensors.api``."""
    import importlib
    import sys

    try:
        importlib.import_module("omni.physics.tensors.api")
    except ModuleNotFoundError:
        sys.modules["omni.physics.tensors.api"] = importlib.import_module("omni.physics.tensors.impl.api")


_shim_omni_physics_tensors_api()

"""Rest everything follows."""

import gymnasium as gym
import pytest
import torch
from pxr import UsdGeom

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import apply_overrides, collect_presets, parse_overrides

pytestmark = pytest.mark.isaacsim_ci

NUM_ENVS = 4
SEED = 1234
WARMUP_STEPS = 12
ACTION_SCALE = 0.4
# An "isolated" tile vs a "non-isolated" tile differ by at least ~5–10 mean abs RGB units
# in our measurements; rendering noise is < 2.5. The 5.0 threshold sits comfortably between
# the regimes — tighter than 5 risks false positives on noise, looser than 5 risks missing
# real regressions.
TILE_DIFF_THRESHOLD = 5.0


def _max_pairwise_tile_diff(rgb: torch.Tensor) -> float:
    """Mean abs RGB diff between tile_0 and the most-different other tile, in [0, 255] units."""
    rgb_f = rgb.float()
    return max(float((rgb_f[0] - rgb_f[i]).abs().mean()) for i in range(1, rgb_f.shape[0]))


def _apply_overrides(env_cfg, override_args):
    presets = {"env": collect_presets(env_cfg)}
    g, sel, scalar, _ = parse_overrides(override_args, presets)
    hydra_cfg = {"env": env_cfg.to_dict()}
    env_cfg, _ = apply_overrides(env_cfg, None, hydra_cfg, g, sel, scalar, presets)
    return env_cfg


def _build_dexsuite_env(hide_prims: list[str], scale_object_to: float | None = None):
    """Build the dexsuite Lift env with partitioning on and the listed per-env prims hidden."""
    from isaaclab_tasks.manager_based.manipulation.dexsuite.config.kuka_allegro.dexsuite_kuka_allegro_env_cfg import (
        DexsuiteKukaAllegroLiftEnvCfg,
    )

    env_cfg = DexsuiteKukaAllegroLiftEnvCfg()
    env_cfg = _apply_overrides(env_cfg, ["presets=physx,isaacsim_rtx_renderer,rgb128,single_camera,cube"])
    env_cfg.scene.num_envs = NUM_ENVS
    env_cfg.scene.env_spacing = 0.0
    env_cfg.scene.replicate_physics = False
    pc = getattr(env_cfg.observations.perception, "object_point_cloud", None)
    if pc is not None:
        pc.params["visualize"] = False
    if scale_object_to is not None and hasattr(env_cfg.scene.object.spawn, "size"):
        env_cfg.scene.object.spawn.size = (scale_object_to,) * 3

    env = gym.make("Isaac-Dexsuite-Kuka-Allegro-Lift-v0", cfg=env_cfg)

    # Hide selected prims via ``UsdGeom.Imageable.MakeInvisible`` — the renderer skips them
    # but PhysX views remain valid (vs. ``SetActive(False)`` which invalidates the view) and
    # the prims still exist on the stage so RTX's partition path stays engaged.
    stage = env.unwrapped.scene.stage
    for env_idx in range(NUM_ENVS):
        for name in hide_prims:
            p = stage.GetPrimAtPath(f"/World/envs/env_{env_idx}/{name}")
            if p.IsValid() and p.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(p).MakeInvisible()
    return env


def _step_and_capture(env) -> torch.Tensor:
    """Reset, drive a few random-action warmup steps, return per-env RGB tile tensor."""
    env.reset(seed=SEED)
    rng = torch.Generator(device=env.unwrapped.device).manual_seed(SEED)
    action_shape = env.action_space.shape
    for _ in range(WARMUP_STEPS):
        actions = (torch.rand(action_shape, generator=rng, device=env.unwrapped.device) * 2.0 - 1.0) * ACTION_SCALE
        with torch.inference_mode():
            env.step(actions)
    return env.unwrapped.scene.sensors["base_camera"].data.output["rgb"]


def test_partitioning_isolates_rigid_object():
    """Top-level partitioning isolates RigidObjects: dexsuite Lift with Robot hidden.

    Visible content: cube (scaled to 25 cm so it occupies enough pixels for clean signal)
    and the table. Each env's cube ends up at a different world position via the env's
    ``reset_object`` randomization. With per-env isolation working, every tile renders
    only its own cube → tiles differ by >> rendering noise.
    """
    env = _build_dexsuite_env(hide_prims=["Robot"], scale_object_to=0.25)
    try:
        rgb = _step_and_capture(env)
        max_diff = _max_pairwise_tile_diff(rgb)
        assert max_diff > TILE_DIFF_THRESHOLD, (
            f"RigidObject did not isolate per-env (max tile diff {max_diff:.3f} ≤ "
            f"{TILE_DIFF_THRESHOLD}). Top-level partitioning may have regressed."
        )
    finally:
        env.close()


@pytest.mark.xfail(
    reason=(
        "Top-level partitioning does not isolate Articulations in this Isaac Sim build "
        "(measured tile diff ≈ 2.2, identical to partitioning OFF). Confirmed by Nathan "
        "Cournia; Steven Bloemer / FSD has the RTX-side fix in flight. Will XPASS once "
        "the fix lands."
    ),
    strict=False,
)
def test_partitioning_isolates_articulation():
    """Top-level partitioning fails to isolate Articulations: dexsuite Lift with Object + Table hidden.

    Visible content: only the Kuka-Allegro robot, joint poses driven apart by random
    actions during warmup. With isolation working, tiles would differ; instead they
    render near-identical content (RTX articulation path doesn't honor the primvar today).
    """
    env = _build_dexsuite_env(hide_prims=["Object", "table"])
    try:
        rgb = _step_and_capture(env)
        max_diff = _max_pairwise_tile_diff(rgb)
        assert max_diff > TILE_DIFF_THRESHOLD, (
            f"Articulation did not isolate per-env (max tile diff {max_diff:.3f} ≤ "
            f"{TILE_DIFF_THRESHOLD}). Expected today; will XPASS when the RTX articulation "
            "path is fixed."
        )
    finally:
        env.close()
