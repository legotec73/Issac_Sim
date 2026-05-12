# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import torch

from pxr import Sdf, Usd, UsdGeom, UsdShade

from isaaclab.sensors.camera.camera import Camera
from isaaclab.sensors.camera.camera_data import CameraData
from isaaclab.sensors.camera.camera_isp import CameraISP
from isaaclab.sensors.camera.camera_ppisp import (
    CameraPPISPCfg,
    camera_ppisp_cfg_from_usd_shader,
    normalize_camera_ppisp_cfg,
)
from isaaclab.sensors.camera.camera_ppisp_warp import apply_ppisp_to_rgba
from isaaclab.sensors.camera.tiled_camera import TiledCamera
from isaaclab.sensors.camera.tiled_camera_cfg import TiledCameraCfg


def test_ppisp_warp_exposure_increases_ldr_output():
    hdr_color = torch.full((1, 4, 4, 3), 0.25, dtype=torch.float32)
    baseline = torch.zeros((1, 4, 4, 4), dtype=torch.uint8)
    exposed = torch.zeros_like(baseline)

    apply_ppisp_to_rgba(hdr_color, baseline, normalize_camera_ppisp_cfg(CameraPPISPCfg(inputs={"exposureOffset": 0.0})))
    apply_ppisp_to_rgba(hdr_color, exposed, normalize_camera_ppisp_cfg(CameraPPISPCfg(inputs={"exposureOffset": 1.0})))

    assert torch.all(baseline[..., 3] == 255)
    assert torch.all(exposed[..., 3] == 255)
    assert exposed[..., :3].float().mean() > baseline[..., :3].float().mean()


def test_ppisp_warp_responsivity_lifts_dim_input():
    """Responsivity is applied pre-PPISP and recovers near-zero linear inputs."""
    hdr_color = torch.full((1, 4, 4, 3), 1.0e-3, dtype=torch.float32)
    baseline = torch.zeros((1, 4, 4, 4), dtype=torch.uint8)
    boosted = torch.zeros_like(baseline)

    apply_ppisp_to_rgba(hdr_color, baseline, normalize_camera_ppisp_cfg(CameraPPISPCfg(inputs={"responsivity": 1.0})))
    apply_ppisp_to_rgba(hdr_color, boosted, normalize_camera_ppisp_cfg(CameraPPISPCfg(inputs={"responsivity": 1000.0})))

    assert torch.all(baseline[..., 3] == 255)
    assert torch.all(boosted[..., 3] == 255)
    assert boosted[..., :3].float().mean() > baseline[..., :3].float().mean()


def test_ppisp_warp_vignetting_uses_detiled_camera_coordinates():
    hdr_color = torch.full((2, 5, 5, 3), 0.5, dtype=torch.float32)
    rgba = torch.zeros((2, 5, 5, 4), dtype=torch.uint8)

    apply_ppisp_to_rgba(
        hdr_color,
        rgba,
        normalize_camera_ppisp_cfg(
            CameraPPISPCfg(
                inputs={
                    "vignettingAlpha1R": -1.0,
                    "vignettingAlpha1G": -1.0,
                    "vignettingAlpha1B": -1.0,
                }
            )
        ),
    )

    assert torch.all(rgba[:, 2, 2, :3] > rgba[:, 0, 0, :3])
    assert torch.all(rgba[0] == rgba[1])


def test_ppisp_warp_crf_extreme_centers_stay_finite():
    hdr_color = torch.tensor(
        [
            [
                [[0.0, 0.25, 0.5], [0.75, 1.0, 0.5]],
                [[0.0, 0.25, 0.5], [0.75, 1.0, 0.5]],
            ]
        ],
        dtype=torch.float32,
    )
    rgba = torch.zeros((1, 2, 2, 4), dtype=torch.uint8)

    apply_ppisp_to_rgba(
        hdr_color,
        rgba,
        normalize_camera_ppisp_cfg(
            CameraPPISPCfg(
                inputs={
                    "crfCenterR": -100.0,
                    "crfCenterG": 100.0,
                    "crfCenterB": -100.0,
                }
            )
        ),
    )

    assert torch.all(rgba[..., 3] == 255)
    assert torch.all(torch.isfinite(rgba.float()))


def test_camera_wrapper_applies_parsed_ppisp_from_usd_shader():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Camera.Define(stage, "/World/Camera")
    shader = UsdShade.Shader.Define(stage, "/Render/RenderProduct/PPISP")
    shader.CreateInput("exposureOffset", Sdf.ValueTypeNames.Float).Set(1.0)

    ppisp_cfg = camera_ppisp_cfg_from_usd_shader(shader)
    assert ppisp_cfg is not None
    hdr_color = torch.full((1, 4, 4, 3), 0.25, dtype=torch.float32)
    baseline = torch.zeros((1, 4, 4, 4), dtype=torch.uint8)
    rgba = torch.zeros((1, 4, 4, 4), dtype=torch.uint8)
    apply_ppisp_to_rgba(hdr_color, baseline, normalize_camera_ppisp_cfg(CameraPPISPCfg(inputs={"exposureOffset": 0.0})))

    camera = SimpleNamespace(
        _isp_pipeline=CameraISP(ppisp_cfg),
        _renderer_output_data={"rgb_hdr": hdr_color},
        _data=CameraData(output={"rgba": rgba, "rgb": rgba[..., :3]}),
    )

    Camera._apply_isp_if_needed(camera)

    assert torch.all(camera._data.output["rgba"][..., 3] == 255)
    assert torch.all(camera._data.output["rgb"] == camera._data.output["rgba"][..., :3])
    assert camera._data.output["rgb"].float().mean() > baseline[..., :3].float().mean()


def test_tiled_camera_cfg_accepts_camera_ppisp():
    ppisp_cfg = CameraPPISPCfg(inputs={"exposureOffset": 1.0})

    cfg = TiledCameraCfg(
        prim_path="/World/Camera",
        width=4,
        height=4,
        data_types=["rgb"],
        isp_cfg=ppisp_cfg,
    )

    assert cfg.isp_cfg == ppisp_cfg


def test_tiled_camera_alias_uses_camera_ppisp_wrapper():
    ppisp_cfg = normalize_camera_ppisp_cfg(CameraPPISPCfg(inputs={"exposureOffset": 1.0}))
    hdr_color = torch.full((1, 4, 4, 3), 0.25, dtype=torch.float32)
    baseline = torch.zeros((1, 4, 4, 4), dtype=torch.uint8)
    rgba = torch.zeros((1, 4, 4, 4), dtype=torch.uint8)
    apply_ppisp_to_rgba(hdr_color, baseline, normalize_camera_ppisp_cfg(CameraPPISPCfg(inputs={"exposureOffset": 0.0})))

    camera = SimpleNamespace(
        _isp_pipeline=CameraISP(ppisp_cfg),
        _renderer_output_data={"rgb_hdr": hdr_color},
        _data=CameraData(output={"rgba": rgba, "rgb": rgba[..., :3]}),
    )

    TiledCamera._apply_isp_if_needed(camera)

    assert torch.all(camera._data.output["rgba"][..., 3] == 255)
    assert camera._data.output["rgb"].float().mean() > baseline[..., :3].float().mean()
