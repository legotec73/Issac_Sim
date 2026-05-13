# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validate the camera PPISP wrapper applied to a 3D Gaussian (NuRec /
ParticleField) scene through the ``isaac_rtx`` renderer.

The scene is synthesised at test time by :mod:`generate_synthetic_gaussian_asset` — a few
large fully-opaque Gaussians of known colors arranged in front of the camera,
bound to ``ParticleFieldEmissive.mdl`` with ``apply_inverse_tonemap=0`` and
``apply_srgb_linear=0`` so the wrapper PPISP is the only ISP authority.

The wrapper PPISP cfg
(:func:`generate_synthetic_gaussian_asset.make_aggressive_ppisp_cfg`) engages every PPISP
feature past its subtle-correction defaults so the integration test can check
*semantic invariants* of the PPISP pipeline (vignetting darkens corners,
exposure increases mean, no overflow above 255, output stays in [0, 255])
instead of doing a fidelity-against-baked comparison — which would have to
absorb renderer-internal HDR-magnitude calibration drift between renderers.

Renderer parametrization:
  * ``isaac_rtx`` is the only renderer exercised by this test.
  * ``ovrtx`` coverage lives in ``test_camera_ppisp_gaussian_ovrtx.py``, which
    builds an ``InteractiveScene`` so cameras land under ``/World/envs/env_0/``
    (``ovrtx`` hard-requires that namespace).
  * ``newton_warp`` coverage lives in ``test_camera_ppisp_gaussian_newton.py``,
    which builds an ``InteractiveScene`` with a Newton-backed
    ``SimulationCfg`` to give Newton the model it needs.
"""

"""Launch Isaac Sim Simulator first."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, enable_cameras=True).app

"""Rest everything follows."""

import contextlib
import tempfile

import pytest
import torch
from generate_synthetic_gaussian_asset import (
    assert_ppisp_invariants,
    assert_ppisp_lifts_exposure,
    make_aggressive_ppisp_cfg,
    make_synthetic_gaussian_usd,
)

import omni.replicator.core as rep

import isaaclab.sim as sim_utils
from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.sensors.camera import Camera, CameraCfg


def _collect_renderer_cfg_params() -> list:
    """Return pytest.param entries for installed RTX-backed renderer packages.

    Each renderer lives in its own optional package; a missing package is silently
    excluded so tests run on partial installs. ``ovrtx`` and ``newton_warp`` are
    not listed here — their dedicated tests
    (``test_camera_ppisp_gaussian_ovrtx.py`` / ``test_camera_ppisp_gaussian_newton.py``)
    use ``InteractiveScene`` so cameras land under ``/World/envs/env_0/``.
    """
    params: list = []
    try:
        from isaaclab_physx.renderers import IsaacRtxRendererCfg

        params.append(pytest.param(IsaacRtxRendererCfg, id="isaac_rtx"))
    except ImportError:
        pass
    return params


_RENDERER_CFG_PARAMS = _collect_renderer_cfg_params()

# The synthetic asset's default prim is ``/World``; the camera is authored at
# ``Cameras/<CAMERA_NAME>`` underneath it. Each tile references the synthetic
# asset under its own ``/World/Scenes/Scene_<i>`` xform so a single regex prim
# path captures all cameras for both the 1- and N-tile tests.
SCENES_ROOT = "/World/Scenes"
SCENE_PREFIX = f"{SCENES_ROOT}/Scene"
CAMERA_NAME = "test_cam"
SCENE_CAMERA_REGEX = f"{SCENE_PREFIX}_.*/Cameras/{CAMERA_NAME}"

HEIGHT = 128
WIDTH = 128

STABILISATION_STEPS = 5
SIM_DT = 0.01

# Number of tiles for the multi-tile coverage variant.
MULTI_TILE_COUNT = 4

# Skip the gaussian-on-IsaacRtx tests by default: PhysX wedges in
# ``PhysxManager.forward`` on the first sim step when the scene is built via
# bare ``SimulationContext`` + ``create_prim`` (as opposed to ``InteractiveScene``).
# Reproduced on a plain sphere/cube scene with no PPISP and no splat, so the
# trigger is the minimal-scene setup, not the gaussian asset. ``xfail`` doesn't
# help here — the test body still runs and wedges the whole pytest session, so
# the marker has to be ``skip``. The PPISP-side wiring this test exercises is
# independently covered by the unit tests in ``source/isaaclab_ppisp/test/`` and
# by the Newton / OVRTX gaussian tests (which use ``InteractiveScene`` with
# non-PhysX physics).
_SKIP_ISAAC_RTX_GAUSSIAN_PPISP = pytest.mark.skip(
    reason=(
        "PhysX hangs in PhysxManager.forward on the first sim step when the scene is built "
        "via bare SimulationContext + create_prim instead of InteractiveScene; tracked separately"
    ),
)


@contextlib.contextmanager
def _fresh_sim_with_asset(usd_path: str, device: str, num_tiles: int = 1):
    """Yield a SimulationContext with ``usd_path`` referenced ``num_tiles`` times
    under ``/World/Scenes/Scene_<i>``.

    The N references all sit at the world origin so every tiled camera observes
    the same local scene; that is sufficient for the wrapper PPISP invariant
    checks, which run independently per tile. Replicator state is torn down on
    exit so the next render starts from a clean slate.
    """
    sim_utils.create_new_stage()
    sim_cfg = sim_utils.SimulationCfg(dt=SIM_DT, device=device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim_utils.create_prim(SCENES_ROOT, "Xform")
    for i in range(num_tiles):
        sim_utils.create_prim(f"{SCENE_PREFIX}_{i}", "Xform", usd_path=usd_path)
    sim_utils.update_stage()
    try:
        yield sim
    finally:
        rep.vp_manager.destroy_hydra_textures("Replicator")
        sim.stop()
        sim.clear_instance()


def _render_scene(
    usd_path: str,
    renderer_cfg: RendererCfg,
    device: str,
    num_tiles: int = 1,
) -> dict[str, torch.Tensor]:
    """Render the synthetic gaussian asset ``num_tiles`` times through the wrapper
    PPISP and return a dict with the ``rgb`` (LDR) and ``rgb_hdr`` (HDR) outputs."""
    ppisp_cfg = make_aggressive_ppisp_cfg()
    with _fresh_sim_with_asset(usd_path, device, num_tiles=num_tiles) as sim:
        cfg = CameraCfg(
            prim_path=SCENE_CAMERA_REGEX,
            update_period=0.0,
            height=HEIGHT,
            width=WIDTH,
            data_types=["rgb", "rgb_hdr"],
            spawn=None,  # use the camera authored in the synthetic asset
            isp_cfg=ppisp_cfg,
            renderer_cfg=renderer_cfg,
        )
        camera = Camera(cfg)
        sim.reset()
        for _ in range(STABILISATION_STEPS):
            sim.step()
        camera.update(SIM_DT)
        outputs = {name: tensor.clone().detach().cpu().to(torch.float32) for name, tensor in camera.data.output.items()}
        del camera
        return outputs


if not _RENDERER_CFG_PARAMS:
    pytest.skip(
        "No renderer packages installed (isaaclab_physx).",
        allow_module_level=True,
    )


@pytest.mark.parametrize("device", ["cuda:0"])
@pytest.mark.parametrize("renderer_cfg_cls", _RENDERER_CFG_PARAMS)
@pytest.mark.isaacsim_ci
@_SKIP_ISAAC_RTX_GAUSSIAN_PPISP
def test_camera_ppisp_wrapper_signatures_on_synthetic_gaussians(renderer_cfg_cls, device):
    """Wrapper PPISP via ``isaac_rtx`` must show every PPISP-feature signature.

    Renders a synthetic RGBW gaussian grid through ``isaac_rtx`` + the aggressive
    wrapper PPISP cfg and asserts (via :func:`assert_ppisp_invariants`):

    1. **Non-degenerate frame** — content is rendered (not pure black / pure white).
    2. **Vignetting** — each corner patch mean is meaningfully below the center mean.
    3. **Exposure** — center patch is bright (the +2 stop boost lifts the gaussian
       colors well into the upper half of the 0-255 range).
    4. **CRF clamping** — output stays in [0, 255] with no overflow.
    """
    with tempfile.TemporaryDirectory(prefix="isaaclab-synth-gauss-") as tmpdir:
        asset_path = make_synthetic_gaussian_usd(f"{tmpdir}/synthetic_gaussians.usda")
        output = _render_scene(asset_path, renderer_cfg=renderer_cfg_cls(), device=device)
    assert_ppisp_lifts_exposure(output["rgb_hdr"][0], output["rgb"][0], label="isaac_rtx")
    assert_ppisp_invariants(output["rgb"][0], label="isaac_rtx")


@pytest.mark.parametrize("device", ["cuda:0"])
@pytest.mark.parametrize("renderer_cfg_cls", _RENDERER_CFG_PARAMS)
@pytest.mark.isaacsim_ci
@_SKIP_ISAAC_RTX_GAUSSIAN_PPISP
def test_camera_ppisp_wrapper_signatures_on_synthetic_gaussians_multitile(renderer_cfg_cls, device):
    """Multi-tile wrapper PPISP via ``isaac_rtx`` must hold the same invariants
    independently for every tile.

    Authors :data:`MULTI_TILE_COUNT` references to the synthetic asset under
    ``/World/Scenes/Scene_<i>`` and binds a single Camera whose prim path is the
    regex :data:`SCENE_CAMERA_REGEX`. ``camera.data.output["rgb"]`` then carries
    one frame per matched camera; each tile is asserted independently.
    """
    with tempfile.TemporaryDirectory(prefix="isaaclab-synth-gauss-") as tmpdir:
        asset_path = make_synthetic_gaussian_usd(f"{tmpdir}/synthetic_gaussians.usda")
        output = _render_scene(
            asset_path,
            renderer_cfg=renderer_cfg_cls(),
            device=device,
            num_tiles=MULTI_TILE_COUNT,
        )

    rgb = output["rgb"]
    rgb_hdr = output["rgb_hdr"]
    assert rgb.shape[0] == MULTI_TILE_COUNT, (
        f"Expected {MULTI_TILE_COUNT} tiles, got shape={tuple(rgb.shape)}. "
        f"Check that the camera regex {SCENE_CAMERA_REGEX} resolves to all replicated scene cameras."
    )
    for i in range(MULTI_TILE_COUNT):
        assert_ppisp_lifts_exposure(rgb_hdr[i], rgb[i], label=f"isaac_rtx tile {i}")
        assert_ppisp_invariants(rgb[i], label=f"isaac_rtx tile {i}")
