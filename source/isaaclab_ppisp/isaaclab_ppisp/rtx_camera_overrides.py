# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RTX-specific per-camera-prim USD overrides authored when PPISP is active.

Kept in a Kit-free module (no ``omni.*`` imports) so it can be unit-tested
without booting Isaac Sim. Both Kit-driven Isaac RTX and Kit-less OVRTX embed
the same RTX core and author the same exposure schema, so the helper lives
here in :mod:`isaaclab_ppisp` and is called from both backends'
``prepare_cameras`` hook.
"""

from __future__ import annotations

from typing import Any

# Neutral RTX-side exposure values authored on the camera prim when PPISP is
# the ISP authority. RTX otherwise compounds its own physical-camera exposure
# model on top of PPISP, leaving the HDR AOV under- or over-exposed. PPISP
# supplies its own ``responsivity`` / ``exposureOffset``; pinning the
# stage-side values keeps RTX's exposure stage a no-op.
_NEUTRAL_CAMERA_EXPOSURE: tuple[tuple[str, float], ...] = (
    ("exposure", 0.0),
    ("exposure:fStop", 1.0),
    ("exposure:iso", 100.0),
    ("exposure:responsivity", 1.0),
    ("exposure:time", 1.0),
)


def apply_rtx_exposure_overrides(stage: Any, prim_paths: list[str]) -> None:
    """Pin RTX-side exposure to neutral and apply the API schema on each camera prim.

    On every prim in ``prim_paths``:

    1. Author neutral ``exposure:*`` values from
       :data:`_NEUTRAL_CAMERA_EXPOSURE`.
    2. Apply the ``OmniRtxCameraExposureAPI_1`` API schema via
       ``SetMetadata("apiSchemas", ...)``. In Kit, ``omni.kit``'s USD
       watcher pumps a camera prim's ``exposure:*`` attributes into the
       carb settings RTX consumes automatically. ``Sdf.TokenListOp``
       metadata is used rather than ``Usd.Prim.ApplyAPI`` so this does not
       require the USD ``PlugRegistry`` to have discovered the RTX-settings
       schema plugin yet.

    Existing API schemas on the prim are preserved — the RTX schema is
    prepended, not replaced.

    Args:
        stage: USD stage containing the camera prim(s).
        prim_paths: Resolved camera prim paths (typically one per env).
    """
    from pxr import Sdf

    for prim_path in prim_paths:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            continue
        current = prim.GetMetadata("apiSchemas") or Sdf.TokenListOp()
        existing = list(current.prependedItems) + list(current.explicitItems) + list(current.appendedItems)
        if "OmniRtxCameraExposureAPI_1" not in existing:
            merged = Sdf.TokenListOp.Create(prependedItems=["OmniRtxCameraExposureAPI_1", *existing])
            prim.SetMetadata("apiSchemas", merged)
        for attr_name, attr_value in _NEUTRAL_CAMERA_EXPOSURE:
            attr = prim.GetAttribute(attr_name)
            if not attr:
                attr = prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Float)
            attr.Set(float(attr_value))
