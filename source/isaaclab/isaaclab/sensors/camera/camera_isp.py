# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wrapper-side ISP encapsulation for camera sensors.

``ISP`` is the image-signal-processing pipeline that runs at the
:class:`~isaaclab.sensors.camera.Camera` wrapper boundary, after the renderer
has produced an HDR AOV.

Responsibilities owned by :class:`CameraISP`:

* Allocate the renderer-side HDR input buffer once the renderer's output
  contract is known.
* Apply the ISP kernel (:func:`~isaaclab.sensors.camera.camera_ppisp_warp.apply_ppisp_to_rgba`)
  on every render tick to convert HDR scene-linear color into LDR RGBA.

"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import torch

from .camera_ppisp import (
    CameraPPISPCfg,
    auto_any_ppisp_cfg,
    auto_camera_ppisp_cfg,
    normalize_camera_ppisp_cfg,
)
from .camera_ppisp_warp import apply_ppisp_to_rgba

if TYPE_CHECKING:
    from isaaclab.renderers.output_contract import RenderBufferKind, RenderBufferSpec


class CameraISPMode(StrEnum):
    """Sentinel modes for :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg`.

    Selects how :class:`~isaaclab.sensors.camera.Camera` discovers the ISP
    configuration from the stage at construction time. ``isp_cfg=None``
    disables wrapper-side ISP entirely; the enum carries only the *active*
    discovery strategies.
    """

    AUTO_CAMERA = "auto_camera"
    """Discover an ISP cfg bound to this camera via a USD ``RenderProduct``.

    Walks the stage for a ``RenderProduct`` whose ``camera`` relationship
    targets this camera's prim. If found and it has an ISP shader child,
    parses the shader. Resolves to ``None`` (no ISP) if no match is found.
    """

    AUTO_ANY = "auto_any"
    """Same as :attr:`AUTO_CAMERA`, then fall back to the first ISP shader anywhere on the stage.

    Used to honour a stage-wide ISP authoring even when no ``RenderProduct``
    binds the shader explicitly to this camera. Resolves to ``None`` only
    when the stage contains no ISP shader at all.
    """


# Registry of (camera-bound, any-on-stage) discoverer pairs — one entry per
# ISP implementation. Sentinel resolution iterates this list; the first
# non-None return wins. Today there is a single entry (PPISP).
ISP_DISCOVERERS: list[tuple[Callable[[Any, str], CameraPPISPCfg | None], Callable[[Any], CameraPPISPCfg | None]]] = [
    (auto_camera_ppisp_cfg, auto_any_ppisp_cfg),
]


def resolve_isp_cfg_from_mode(mode: CameraISPMode, stage: Any, camera_prim_path: str) -> CameraPPISPCfg | None:
    """Resolve a :class:`CameraISPMode` sentinel to a concrete ISP cfg.

    Iterates :data:`ISP_DISCOVERERS`:

    * **Phase 1** (runs for both modes): try each impl's camera-bound discoverer.
    * **Phase 2** (:attr:`CameraISPMode.AUTO_ANY` only): try each impl's
      any-on-stage fallback.

    Returns the first non-``None`` discoverer result; otherwise ``None``.

    Args:
        mode: One of the :class:`CameraISPMode` values.
        stage: USD stage to search.
        camera_prim_path: Absolute camera prim path used for camera-bound discovery.

    Returns:
        A concrete ISP cfg (today: :class:`~isaaclab.sensors.camera.camera_ppisp.CameraPPISPCfg`)
        or ``None`` if no ISP authoring matched.
    """
    for for_camera_fn, _ in ISP_DISCOVERERS:
        cfg = for_camera_fn(stage, camera_prim_path)
        if cfg is not None:
            return cfg
    if mode == CameraISPMode.AUTO_ANY:
        for _, any_fn in ISP_DISCOVERERS:
            cfg = any_fn(stage)
            if cfg is not None:
                return cfg
    return None


class CameraISP:
    """Encapsulates the wrapper-side ISP pipeline applied on the renderer HDR output.

    Owns two pieces of ISP behavior the camera sensor would otherwise have to
    inline:

    1. HDR input-buffer allocation on the renderer's output dict.
    2. Per-render-tick kernel dispatch that converts HDR → LDR in place.

    Today only :class:`~isaaclab.sensors.camera.camera_ppisp.CameraPPISPCfg` is
    accepted; future ISP implementations can either subclass or be selected by
    cfg type without changes to the camera sensor.
    """

    def __init__(self, cfg: CameraPPISPCfg, stage: Any = None):
        """Initialize the ISP wrapper.

        Normalises ``cfg`` on construction (validates input keys, fills
        defaults, and — when ``cfg.shader_prim_path`` is set and ``stage`` is
        non-``None`` — merges shader-authored values with user overrides).

        Args:
            cfg: The ISP configuration (today :class:`CameraPPISPCfg`).
            stage: Optional USD stage used to resolve ``cfg.shader_prim_path``.
                Pass the camera's stage when the cfg may carry a shader path.
        """
        self.cfg = normalize_camera_ppisp_cfg(cfg, stage=stage)

    def allocate_hdr_buffer(
        self,
        renderer_output_data: dict[str, torch.Tensor],
        hdr_kind: RenderBufferKind,
        hdr_spec: RenderBufferSpec | None,
        *,
        batch: int,
        height: int,
        width: int,
        device: torch.device | str,
        renderer_name: str,
    ) -> None:
        """Ensure the renderer output dict has an HDR input buffer for the ISP to consume.

        Called once during camera initialization, after the renderer's output
        contract is known. The wrapper ISP consumes scene-linear HDR color but
        the camera typically publishes only the user-requested LDR outputs, so
        this method allocates the HDR buffer even when ``RGB_HDR`` is not part
        of ``CameraData.output``.

        Args:
            renderer_output_data: The renderer's output buffer dict, modified
                in place.
            hdr_kind: The output-contract key the renderer writes HDR into.
            hdr_spec: The renderer's :class:`~isaaclab.renderers.output_contract.RenderBufferSpec`
                for ``hdr_kind``; must be non-``None``.
            batch: Number of cameras (envs) in this view.
            height: Render height [pixels].
            width: Render width [pixels].
            device: Torch device on which to allocate the buffer.
            renderer_name: Renderer class name, used to enrich the error if the
                renderer does not advertise an HDR output.

        Raises:
            RuntimeError: If ``hdr_spec`` is ``None`` (renderer cannot supply
                the HDR AOV the ISP requires).
        """
        if hdr_spec is None:
            raise RuntimeError(f"Renderer {renderer_name} does not support CAMERA ISP RGB HDR input.")
        key = str(hdr_kind)
        if key not in renderer_output_data:
            renderer_output_data[key] = torch.zeros(
                (batch, height, width, hdr_spec.channels),
                dtype=hdr_spec.dtype,
                device=device,
            ).contiguous()

    def apply(self, hdr: torch.Tensor, rgba: torch.Tensor) -> None:
        """Run the ISP kernel: HDR scene-linear → LDR RGBA, in place on ``rgba``."""
        apply_ppisp_to_rgba(hdr, rgba, self.cfg)
