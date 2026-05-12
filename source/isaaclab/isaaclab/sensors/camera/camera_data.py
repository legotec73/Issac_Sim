# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import warp as wp

# Re-exported as part of the public isaaclab.sensors.camera API
from isaaclab.renderers.output_contract import RenderBufferKind, RenderBufferSpec
from isaaclab.utils.math import convert_camera_frame_orientation_convention
from isaaclab.utils.warp import ProxyArray

__all__ = ["CameraData", "RenderBufferKind", "RenderBufferSpec"]


@dataclass
class CameraData:
    """Data container for the camera sensor."""

    ##
    # Frame state.
    ##

    pos_w: ProxyArray | None = None
    """Position of the sensor origin in world frame, following ROS convention.

    Shape is (N,), dtype ``wp.vec3f``. In torch this resolves to (N, 3).
    """

    quat_w_world: ProxyArray | None = None
    """Quaternion orientation `(x, y, z, w)` of the sensor origin in world frame, following the world coordinate frame

    .. note::
        World frame convention follows the camera aligned with forward axis +X and up axis +Z.

    Shape is (N,), dtype ``wp.quatf``. In torch this resolves to (N, 4).
    """

    ##
    # Camera data
    ##

    image_shape: tuple[int, int] | None = None
    """A tuple containing (height, width) of the camera sensor."""

    intrinsic_matrices: ProxyArray | None = None
    """The intrinsic matrices for the camera.

    Shape is (N, 3, 3) where N is the number of sensors.
    """

    output: dict[str, ProxyArray] | None = None
    """The retrieved sensor data with sensor types as key.

    The format of the data is available in the `Replicator Documentation`_. For semantic-based data,
    this corresponds to the ``"data"`` key in the output of the sensor.

    .. _Replicator Documentation: https://docs.omniverse.nvidia.com/prod_extensions/prod_extensions/ext_replicator/annotators_details.html#annotator-output
    """

    info: dict[str, Any] | None = None
    """The retrieved sensor info with sensor types as key.

    This contains extra information provided by the sensor such as semantic segmentation label mapping, prim paths.
    For semantic-based data, this corresponds to the ``"info"`` key in the output of the sensor. For other sensor
    types, the info is empty.
    """

    _quat_w_ros_cache: ProxyArray | None = None
    _quat_w_opengl_cache: ProxyArray | None = None

    @staticmethod
    def _torch_dtype_to_warp(dtype: torch.dtype):
        """Map torch dtypes used by camera buffers to Warp dtypes."""
        if dtype == torch.float32 or dtype == torch.float:
            return wp.float32
        if dtype == torch.uint8:
            return wp.uint8
        if dtype == torch.int32:
            return wp.int32
        if dtype == torch.uint32:
            return wp.uint32
        raise ValueError(f"Unsupported camera buffer dtype for ProxyArray allocation: {dtype}.")

    @staticmethod
    def allocate_proxy(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device | str) -> ProxyArray:
        """Allocate a Warp-owned buffer and expose it as a :class:`ProxyArray`."""
        return ProxyArray(wp.zeros(shape, dtype=CameraData._torch_dtype_to_warp(dtype), device=str(device)))

    @classmethod
    def allocate(
        cls,
        data_types: list[str],
        height: int,
        width: int,
        num_views: int,
        device: torch.device | str,
        supported_specs: dict[RenderBufferKind, RenderBufferSpec],
    ) -> CameraData:
        """Build a :class:`CameraData` with output buffers pre-allocated.

        Allocates one ``(num_views, height, width, channels)`` :class:`ProxyArray` per kind
        in the intersection of ``data_types`` and ``supported_specs``, using
        the channels and dtype from each :class:`RenderBufferSpec`.

        Args:
            data_types: Requested output names (typically :attr:`CameraCfg.data_types`).
                Every name must be a member of :class:`RenderBufferKind`.
            height: Image height in pixels.
            width: Image width in pixels.
            num_views: Number of camera views (batch dimension).
            device: Torch device on which to allocate the buffers.
            supported_specs: Per-buffer layout the active renderer can produce,
                keyed by :class:`RenderBufferKind`. Names absent from this mapping
                are not allocated.

        Returns:
            A new :class:`CameraData` with :attr:`image_shape`, :attr:`output`,
            and :attr:`info` populated; all other fields at their defaults.

        Raises:
            ValueError: If ``data_types`` contains names that are not members of
                :class:`RenderBufferKind`.
        """
        requested: set[RenderBufferKind] = set()
        unknown: list[str] = []
        for name in data_types:
            try:
                requested.add(RenderBufferKind(name))
            except ValueError:
                unknown.append(name)
        if unknown:
            raise ValueError(f"Unknown RenderBufferKind name(s): {unknown}. Expected members of RenderBufferKind.")
        # rgb is exposed as a view into rgba when the renderer publishes both,
        # so requesting either one allocates the shared rgba buffer.
        rgb_alias = (
            RenderBufferKind.RGBA in supported_specs
            and RenderBufferKind.RGB in supported_specs
            and (RenderBufferKind.RGB in requested or RenderBufferKind.RGBA in requested)
        )
        if rgb_alias:
            requested.update({RenderBufferKind.RGB, RenderBufferKind.RGBA})

        buffers: dict[str, ProxyArray] = {}
        for name, spec in supported_specs.items():
            if name not in requested:
                continue
            if rgb_alias and name == RenderBufferKind.RGB:
                continue
            buffers[str(name)] = cls.allocate_proxy((num_views, height, width, spec.channels), spec.dtype, device)
        if rgb_alias:
            rgba_torch = buffers[str(RenderBufferKind.RGBA)].torch
            buffers[str(RenderBufferKind.RGB)] = ProxyArray(wp.from_torch(rgba_torch[..., :3]))

        return cls(
            image_shape=(height, width),
            output=buffers,
            info={name: None for name in buffers},
        )

    ##
    # Additional Frame orientation conventions
    ##

    @property
    def quat_w_ros(self) -> ProxyArray:
        """Quaternion orientation `(x, y, z, w)` of the sensor origin in the world frame, following ROS convention.

        .. note::
            ROS convention follows the camera aligned with forward axis +Z and up axis -Y.

        Shape is (N,), dtype ``wp.quatf``. In torch this resolves to (N, 4).
        """
        if self.quat_w_world is None:
            raise RuntimeError("CameraData.quat_w_world is not initialized.")
        quat = convert_camera_frame_orientation_convention(self.quat_w_world.torch, origin="world", target="ros")
        self._quat_w_ros_cache = ProxyArray(wp.from_torch(quat.contiguous(), dtype=wp.quatf))
        return self._quat_w_ros_cache

    @property
    def quat_w_opengl(self) -> ProxyArray:
        """Quaternion orientation `(x, y, z, w)` of the sensor origin in the world frame, following
        Opengl / USD Camera convention.

        .. note::
            OpenGL convention follows the camera aligned with forward axis -Z and up axis +Y.

        Shape is (N,), dtype ``wp.quatf``. In torch this resolves to (N, 4).
        """
        if self.quat_w_world is None:
            raise RuntimeError("CameraData.quat_w_world is not initialized.")
        quat = convert_camera_frame_orientation_convention(self.quat_w_world.torch, origin="world", target="opengl")
        self._quat_w_opengl_cache = ProxyArray(wp.from_torch(quat.contiguous(), dtype=wp.quatf))
        return self._quat_w_opengl_cache
