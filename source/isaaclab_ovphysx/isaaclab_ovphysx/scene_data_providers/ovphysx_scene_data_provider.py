# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVPhysX scene data provider for the kitless ovphysx backend."""

from __future__ import annotations

import logging
import re
from typing import Any

from isaaclab.physics.base_scene_data_provider import BaseSceneDataProvider

logger = logging.getLogger(__name__)


class OvPhysxSceneDataProvider(BaseSceneDataProvider):
    """Scene data provider for the OVPhysX kitless physics backend.

    OVPhysX runs the same PhysX C++ core as :class:`~isaaclab_physx.scene_data_providers.PhysxSceneDataProvider`
    but exposes it through the ovphysx wheel's TensorBinding API rather than the
    Omniverse tensor views. The provider mirrors PhysX's strategy: build a Newton
    model from the scene's :class:`~isaaclab.cloner.ClonePlan` map (gated on
    ``requires_newton_model``), then on every :meth:`update` read body poses
    through ovphysx ``TensorBinding`` objects and write them into the Newton
    state's ``body_q`` via a single Warp kernel.

    Supports:

    * body poses via ovphysx ``TT.RIGID_BODY_POSE`` and ``TT.ARTICULATION_LINK_POSE`` bindings,
      with :class:`~isaaclab.sim.views.FrameView` fallback for prims neither binding covers,
    * body velocities via ``TT.RIGID_BODY_VELOCITY`` and ``TT.ARTICULATION_LINK_VELOCITY`` bindings,
    * camera poses via USD stage walk (same as :class:`~isaaclab_physx.scene_data_providers.PhysxSceneDataProvider`),
    * USD stage handle,
    * Newton model/state (built locally from the scene's per-group :class:`~isaaclab.cloner.ClonePlan`
      map when ``requires_newton_model`` is set).
    """

    # ---- Init -----------------------------------------------------------------------------

    def __init__(self, stage, simulation_context) -> None:
        """Initialize the OVPhysX scene data provider.

        Args:
            stage: USD stage handle.
            simulation_context: Active simulation context.
        """
        from isaaclab_ovphysx.physics import OvPhysxManager as SimulationManager

        self._simulation_context = simulation_context
        self._stage = stage
        self._simulation_manager = SimulationManager

        self._num_envs: int | None = None
        self._warned_once: set[str] = set()
        self._metadata = {"physics_backend": "ovphysx"}

        requirements = self._simulation_context.get_scene_data_requirements()
        self._needs_newton_sync = bool(requirements.requires_newton_model)

        self._device = getattr(self._simulation_context, "device", "cuda:0")
        self._newton_model = None
        self._newton_state = None
        self._num_envs_at_last_newton_build: int | None = None
        self._rigid_body_paths: list[str] = []
        self._rigid_body_view_paths: list[str] = []

        # Binding state (populated in later tasks).
        self._physx = None
        self._bindings: dict[int, Any] = {}
        self._articulation_link_bindings: list[Any] = []
        self._xform_views: dict[str, Any] = {}
        self._xform_view_failures: set[str] = set()
        self._view_body_index_map: dict[str, list[int]] = {}
        self._view_order_tensors: dict[str, Any] = {}

        # Reused pose buffers (avoid per-call allocations).
        self._pose_buf_num_bodies = 0
        self._positions_buf = None
        self._orientations_buf = None
        self._covered_buf = None
        self._xform_mask_buf = None

        # Last load outcome (tests / debug): "built" | "missing" | "error".
        self._last_newton_model_build_source: str | None = None
        self._last_newton_model_build_elapsed_ms: float | None = None

        if self._stage is None:
            raise RuntimeError(
                "[OvPhysxSceneDataProvider] USD stage is None. Ensure the simulation context "
                "has a valid stage when using Newton/Rerun/Viser visualizers."
            )

    # ---- Environment discovery ------------------------------------------------------------

    def get_num_envs(self) -> int:
        """Return env count from stage discovery, cached once available.

        Returns:
            Number of environments inferred from ``/World/envs/env_<i>`` prim names.
        """
        if self._num_envs is not None and self._num_envs > 0:
            return self._num_envs
        discovered = self._determine_num_envs_in_scene()
        if discovered > 0:
            self._num_envs = discovered
            return discovered
        return 0

    def _determine_num_envs_in_scene(self) -> int:
        """Infer env count from ``/World/envs/env_<id>`` prims.

        Returns:
            Number of environments inferred from the stage, or 0 when none are found.
        """
        if self._stage is None:
            return 0
        max_env_id = -1
        env_name_re = re.compile(r"^env_(\d+)$")
        envs_root = self._stage.GetPrimAtPath("/World/envs")
        if envs_root.IsValid():
            for child in envs_root.GetChildren():
                if match := env_name_re.match(child.GetName()):
                    max_env_id = max(max_env_id, int(match.group(1)))
        return max_env_id + 1 if max_env_id >= 0 else 0

    def _warn_once(self, key: str, message: str, *args, level: int = logging.WARNING) -> None:
        """Log a warning at most once for ``key``."""
        if key in self._warned_once:
            return
        self._warned_once.add(key)
        logger.log(level, message, *args)

    # ---- Public provider API (skeleton — most methods filled in by later tasks) -----------

    def update(self) -> None:
        """Sync OVPhysX transforms into the full Newton state (one kernel launch).

        Skeleton no-op; the binding-driven sync lands in a later task.
        """
        return

    def get_newton_model(self) -> Any | None:
        """Return the Newton model when ``requires_newton_model`` is set.

        Returns:
            Newton model object, or ``None`` when sync is disabled or unavailable.
        """
        return self._newton_model if self._needs_newton_sync else None

    def get_newton_state(self) -> Any | None:
        """Return the full Newton state when ``requires_newton_model`` is set.

        Returns:
            Newton state object, or ``None`` when sync is disabled or unavailable.
        """
        if not self._needs_newton_sync or self._newton_state is None:
            return None
        return self._newton_state

    def get_usd_stage(self) -> Any:
        """Return USD stage handle.

        Returns:
            USD stage object.
        """
        if self._stage is not None:
            return self._stage
        return getattr(self._simulation_context, "stage", None)

    def get_metadata(self) -> dict[str, Any]:
        """Return provider metadata for visualizers and renderers.

        Returns:
            Metadata dictionary with the backend name and current environment count.
        """
        out = dict(self._metadata)
        out["num_envs"] = self.get_num_envs()
        return out

    def get_transforms(self) -> dict[str, Any] | None:
        """Return merged body transforms (skeleton — lands in a later task)."""
        return None

    def get_velocities(self) -> dict[str, Any] | None:
        """Return body velocities (skeleton — lands in a later task)."""
        return None

    def get_contacts(self) -> dict[str, Any] | None:
        """Return contact data for the OVPhysX provider.

        Returns:
            ``None`` — contacts are not currently implemented in this provider.
        """
        return None

    def get_camera_transforms(self) -> dict[str, Any] | None:
        """Return per-camera, per-env transforms (skeleton — lands in a later task)."""
        return None
