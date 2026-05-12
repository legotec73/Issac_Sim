# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sentinel enum for :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg`.

The renderer backend (which depends on the appropriate ISP implementation
package) is responsible for resolving these sentinels to a concrete cfg and
applying the ISP pipeline. :mod:`isaaclab.sensors.camera` carries the sentinel
through to the renderer without knowing about any specific ISP implementation.
"""

from __future__ import annotations

from enum import StrEnum


class CameraISPMode(StrEnum):
    """Sentinel modes for :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg`.

    Selects how the renderer backend discovers the ISP configuration from the
    USD stage at camera initialization time. ``isp_cfg=None`` disables ISP
    entirely; this enum carries only the *active* discovery strategies.
    """

    AUTO_CAMERA = "auto_camera"
    """Discover an ISP cfg bound to this camera via a USD ``RenderProduct``.

    The renderer walks the stage for a ``RenderProduct`` whose ``camera``
    relationship targets this camera's prim. If found and it has an ISP shader
    child, parses the shader. Resolves to ``None`` (no ISP) if no match.
    """

    AUTO_ANY = "auto_any"
    """Same as :attr:`AUTO_CAMERA`, then fall back to the first ISP shader anywhere on the stage.

    Used to honour a stage-wide ISP authoring even when no ``RenderProduct``
    binds the shader explicitly to this camera. Resolves to ``None`` only
    when the stage contains no ISP shader at all.
    """
