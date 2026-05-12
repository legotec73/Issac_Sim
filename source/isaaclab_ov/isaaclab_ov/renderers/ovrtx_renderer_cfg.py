# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for OVRTX Renderer."""

import tempfile
from pathlib import Path

from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.utils import configclass


@configclass
class OVRTXRendererCfg(RendererCfg):
    """Configuration for OVRTX Renderer.

    The OVRTX renderer uses the ovrtx library for high-fidelity RTX-based rendering.
    width, height, num_envs, and data_types are obtained from the
    :class:`~isaaclab.renderers.camera_render_spec.CameraRenderSpec` when
    :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.create_render_data` is called
    (same pattern as Isaac RTX).
    """

    renderer_type: str = "ovrtx"
    """Type identifier for OVRTX renderer."""

    temp_usd_dir: str = str(Path(tempfile.gettempdir()) / "ovrtx")
    """Directory for temporary combined USD files (scene + injected cameras).
    Used by the OVRTX renderer when building the render scope; must be writable.
    """

    temp_usd_suffix: str = ".usda"
    """File suffix for temporary combined USD files (e.g. '.usda' or '.usdc')."""

    use_cloning: bool = False
    """When True, export only env_0 and use OVRTX clone_usd. When False, export full stage."""

    log_level: str = "verbose"
    """OVRTX carb log level: "verbose", "info", "warn", "error"."""

    log_file_path: str = "/tmp/ovrtx_renderer.log"
    """Path for OVRTX log file."""

    def apply_pre_reset_settings(self, *, require_hdr_output: bool = False) -> None:
        """Author OVRTX-specific carb settings before ``sim.reset()``.

        Disables ``/rtx/rtpt/gaussian/skipTonemapping/enabled`` when
        ``require_hdr_output`` is ``True`` so ``ParticleField`` / 3DGS content
        traverses the HDR → tonemap pipeline and populates the ``HdrColor`` AOV
        the wrapper ISP reads from. OVRTX embeds the RTX core and reads the
        same carb setting as the Kit-driven RTX backend.
        """
        if require_hdr_output:
            from isaaclab.app.settings_manager import get_settings_manager

            get_settings_manager().set_bool("/rtx/rtpt/gaussian/skipTonemapping/enabled", False)
