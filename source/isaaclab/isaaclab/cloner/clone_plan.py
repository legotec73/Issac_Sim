# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class ClonePlan:
    """Flat cloning source of truth.

    Produced by scene planning after representative source prims are assigned. The
    four fields are the flat replication contract consumed by USD, physics, and
    downstream scene-data providers: each source path maps to the destination
    template at the same index, :attr:`clone_mask` selects the environments
    populated from that source, and :attr:`env_root_poses` holds the world pose
    of each environment's root xform so downstream consumers never have to
    reconstruct it from the stage.
    """

    sources: tuple[str, ...]
    """Source prim paths used for replication."""

    destinations: tuple[str, ...]
    """Destination path templates, one per source path."""

    clone_mask: torch.Tensor
    """Boolean tensor of shape ``[len(sources), num_envs]``;
    ``clone_mask[i, j]`` is ``True`` iff env ``j`` was populated from
    :attr:`sources` ``[i]``."""

    env_root_poses: torch.Tensor
    """World pose of each env's root xform [m, m, m, unitless quaternion].
    Shape ``[num_envs, 7]`` packed as ``(x, y, z, qx, qy, qz, qw)``. These are
    the same poses authored by the cloner onto ``/World/envs/env_<i>``, kept in
    the plan so consumers can compute clone world poses without USD lookups."""
