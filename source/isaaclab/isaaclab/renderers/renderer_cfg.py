# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for renderers."""

from isaaclab.utils import configclass


@configclass
class RendererCfg:
    """Configuration for a renderer."""

    renderer_type: str = "default"

    def apply_pre_reset_settings(self, *, require_hdr_output: bool = False) -> None:
        """Author renderer-specific global state that must precede ``sim.reset()``.

        Runs **before** the renderer instance has been built.
        The default implementation is a no-op.

        Args:
            require_hdr_output: ``True`` when the camera requests the ``rgb_hdr``
            data type.
        """
        pass
