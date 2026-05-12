# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVPhysX scene data provider for the kitless ovphysx backend."""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from typing import Any

import torch
import warp as wp

from pxr import UsdGeom, UsdPhysics

from isaaclab.physics.base_scene_data_provider import BaseSceneDataProvider

logger = logging.getLogger(__name__)


@wp.kernel(enable_backward=False)
def _set_body_q_kernel(
    positions: wp.array(dtype=wp.vec3),
    orientations: wp.array(dtype=wp.quatf),
    body_q: wp.array(dtype=wp.transformf),
):
    """Write pose arrays into Newton ``body_q`` in one-to-one index order."""
    i = wp.tid()
    body_q[i] = wp.transformf(positions[i], orientations[i])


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

    * body poses via ovphysx ``TT.RIGID_BODY_POSE`` and ``TT.LINK_POSE`` bindings,
      with :class:`~isaaclab.sim.views.FrameView` fallback for prims neither binding covers,
    * body velocities via ``TT.RIGID_BODY_VELOCITY`` and ``TT.LINK_VELOCITY`` bindings,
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

        if self._needs_newton_sync:
            self._build_newton_model_from_clone_plan()
            self._setup_scene_bindings()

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

    # ---- Newton model build (parallels PhysxSceneDataProvider) ----------------------------

    def _refresh_newton_model_if_needed(self) -> None:
        """Reload Newton model/state when the discovered env count changes."""
        num_envs = self.get_num_envs()
        if num_envs <= 0:
            return
        needs_rebuild = self._newton_model is None or self._newton_state is None
        needs_rebuild = needs_rebuild or (self._num_envs_at_last_newton_build != num_envs)
        if needs_rebuild:
            self._build_newton_model_from_clone_plan()

    def _build_newton_model_from_clone_plan(self) -> None:
        """Build the Newton model and state from the scene's :class:`ClonePlan`.

        Mirrors the equivalent method on
        :class:`~isaaclab_physx.scene_data_providers.PhysxSceneDataProvider`: reads
        the plan :meth:`~isaaclab.scene.InteractiveScene.clone_environments` publishes
        on :class:`~isaaclab.sim.SimulationContext`, validates the flat
        ``(sources, destinations, mask)`` shape ``newton_visualizer_prebuild`` expects,
        reads per-env world positions off the env-level prims' ``xformOp:translate``,
        and caches the resulting model/state. Pre-condition violations are logged and
        Newton state cleared.
        """
        start_t = time.perf_counter()
        source = "missing"
        try:
            plan = self._simulation_context.get_clone_plan()
            if plan is None:
                raise RuntimeError("No clone plan on simulation context.")
            from isaaclab_newton.cloner.newton_replicate import newton_visualizer_prebuild

            if len(plan.sources) != len(plan.destinations):
                raise RuntimeError(
                    f"Clone plan sources and destinations disagree: {len(plan.sources)} != {len(plan.destinations)}"
                )
            if plan.clone_mask.dim() != 2 or plan.clone_mask.size(0) != len(plan.sources):
                raise RuntimeError(
                    f"Clone plan mask shape {tuple(plan.clone_mask.shape)} does not match {len(plan.sources)} sources."
                )

            # Drop all-False rows (possible when ``num_prototypes > num_envs``).
            sources, destinations, mask_rows = [], [], []
            for i, (source_path, destination) in enumerate(zip(plan.sources, plan.destinations)):
                if not plan.clone_mask[i].any():
                    continue
                sources.append(source_path)
                destinations.append(destination)
                mask_rows.append(plan.clone_mask[i : i + 1])
            if not sources:
                raise RuntimeError("All clone-plan source rows are empty.")
            mask = torch.cat(mask_rows, dim=0)
            num_envs = plan.clone_mask.size(1)

            # Env-level path template = destination up to the first ``{}``. Per-env world
            # positions: ``xformOp:translate`` read off each env prim; missing prims fall through.
            env_path_template = destinations[0].split("{}")[0] + "{}"
            positions = torch.zeros((num_envs, 3), dtype=torch.float32, device=self._device)
            for i in range(num_envs):
                prim = self._stage.GetPrimAtPath(env_path_template.format(i))
                if prim.IsValid() and (v := prim.GetAttribute("xformOp:translate").Get()) is not None:
                    positions[i] = torch.tensor([v[0], v[1], v[2]], device=self._device)

            model, state = newton_visualizer_prebuild(
                stage=self._stage,
                sources=sources,
                destinations=destinations,
                env_ids=torch.arange(num_envs, dtype=torch.long, device=mask.device),
                mapping=mask,
                positions=positions,
                device=self._device,
                up_axis=UsdGeom.GetStageUpAxis(self._stage),
            )
            if model is None or state is None:
                raise RuntimeError("newton_visualizer_prebuild returned None.")

            self._newton_model, self._newton_state = model, state
            # Newton renamed ``*_key`` → ``*_label`` mid-development; fall back so we work either way.
            label_or_key = lambda kind: list(  # noqa: E731
                getattr(model, f"{kind}_label", None) or getattr(model, f"{kind}_key", [])
            )
            self._rigid_body_paths = label_or_key("body")
            self._rigid_body_view_paths = list(dict.fromkeys(self._rigid_body_paths + label_or_key("articulation")))
            self._num_envs_at_last_newton_build = num_envs
            # Reset pose buffers — rebuilt lazily on next read.
            self._pose_buf_num_bodies = 0
            self._positions_buf = self._orientations_buf = self._covered_buf = self._xform_mask_buf = None
            # Reset binding state — rebuilt lazily on next setup call.
            self._bindings.clear()
            self._articulation_link_bindings.clear()
            self._view_order_tensors.clear()
            self._xform_views.clear()
            self._xform_view_failures.clear()
            source = "built"
        except (ImportError, ModuleNotFoundError) as exc:
            logger.warning("[OvPhysxSceneDataProvider] isaaclab_newton not available: %s", exc)
            self._clear_newton_model_state()
        except RuntimeError as exc:
            logger.error("[OvPhysxSceneDataProvider] %s", exc)
            self._clear_newton_model_state()
        except Exception as exc:
            source = "error"
            logger.error("[OvPhysxSceneDataProvider] Failed to build Newton model from clone plan: %s", exc)
            self._clear_newton_model_state()
        finally:
            self._last_newton_model_build_elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            self._last_newton_model_build_source = source
            logger.debug(
                "[OvPhysxSceneDataProvider] Newton model build source=%s elapsed_ms=%.2f",
                source,
                self._last_newton_model_build_elapsed_ms,
            )

    def _clear_newton_model_state(self) -> None:
        """Clear cached Newton model, state, and rigid-body path lists."""
        self._newton_model = None
        self._newton_state = None
        self._rigid_body_paths = []
        self._rigid_body_view_paths = []
        self._num_envs_at_last_newton_build = None

    # ---- Binding setup (lazy — physx may not be ready at __init__) ------------------------

    def _wildcard_env_paths(self, paths: list[str]) -> list[str]:
        """Convert ``/World/envs/env_0`` paths to a wildcard form for binding patterns.

        Newton models expose body paths anchored at ``env_0``. The ovphysx wheel accepts a
        wildcard pattern that matches every env, so collapsing the per-env paths down to
        one entry per template path lets a single binding cover all environments.

        Args:
            paths: Per-env (env_0) prim paths.

        Returns:
            Deduplicated wildcard-form paths, in input order.
        """
        wildcard = [p.replace("/World/envs/env_0", "/World/envs/env_*") for p in paths if "/World/envs/env_0" in p]
        return list(dict.fromkeys(wildcard)) if wildcard else list(paths)

    def _classify_paths_by_articulation_root(self, paths: list[str]) -> tuple[list[str], dict[str, list[str]]]:
        """Partition Newton body paths into free-rigid and per-articulation-root buckets.

        Args:
            paths: Newton body paths from the prebuilt model (env_0 representatives).

        Returns:
            Tuple of (free-rigid-body paths, mapping of articulation root path to link paths).
        """
        if self._stage is None:
            return list(paths), {}
        free_rigid: list[str] = []
        per_root: dict[str, list[str]] = {}
        for path in paths:
            prim = self._stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            # Walk parents looking for an articulation root.
            root_path: str | None = None
            cursor = prim
            while cursor and cursor.IsValid():
                if cursor.HasAPI(UsdPhysics.ArticulationRootAPI):
                    root_path = cursor.GetPath().pathString
                    break
                parent = cursor.GetParent() if hasattr(cursor, "GetParent") else None
                cursor = parent
            if root_path is not None:
                per_root.setdefault(root_path, []).append(path)
            elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
                free_rigid.append(path)
        return free_rigid, per_root

    def _setup_scene_bindings(self) -> None:
        """Create ovphysx ``TensorBinding``s covering every body the Newton model exposes.

        - One ``TT.RIGID_BODY_POSE`` / ``TT.RIGID_BODY_VELOCITY`` binding for the free rigid bodies (wildcard pattern).
        - One ``TT.LINK_POSE`` / ``TT.LINK_VELOCITY`` binding per articulation root.

        No-op when the ovphysx ``PhysX`` instance is not yet available (warmup deferred).
        """
        from isaaclab_ovphysx import tensor_types as TT  # local: keep heavy ovphysx out of module load

        if self._physx is None:
            self._physx = self._simulation_manager.get_physx_instance()
        if self._physx is None:
            self._warn_once(
                "physx-not-ready",
                "[OvPhysxSceneDataProvider] ovphysx.PhysX instance not yet available; "
                "deferring binding creation until first update().",
                level=logging.DEBUG,
            )
            return

        paths = self._rigid_body_view_paths or self._rigid_body_paths
        if not paths:
            return

        free_rigid, per_root = self._classify_paths_by_articulation_root(paths)

        if free_rigid:
            rigid_pattern = ",".join(self._wildcard_env_paths(free_rigid))
            try:
                self._bindings[TT.RIGID_BODY_POSE] = self._physx.create_tensor_binding(
                    pattern=rigid_pattern, tensor_type=TT.RIGID_BODY_POSE
                )
                self._bindings[TT.RIGID_BODY_VELOCITY] = self._physx.create_tensor_binding(
                    pattern=rigid_pattern, tensor_type=TT.RIGID_BODY_VELOCITY
                )
                self._cache_view_index_map(self._bindings[TT.RIGID_BODY_POSE], key="rigid_body_view")
            except Exception as exc:
                self._warn_once(
                    "rigid-binding-create-failed",
                    "[OvPhysxSceneDataProvider] Failed to create RIGID_BODY_* bindings: %s",
                    exc,
                )

        self._articulation_link_bindings = []
        for root_path in per_root:
            root_pattern = root_path.replace("/World/envs/env_0", "/World/envs/env_*")
            try:
                pose_binding = self._physx.create_tensor_binding(pattern=root_pattern, tensor_type=TT.LINK_POSE)
                vel_binding = self._physx.create_tensor_binding(pattern=root_pattern, tensor_type=TT.LINK_VELOCITY)
                self._articulation_link_bindings.append(
                    {
                        "root_path": root_path,
                        "link_paths": per_root[root_path],
                        "pose": pose_binding,
                        "velocity": vel_binding,
                    }
                )
                self._cache_view_index_map(pose_binding, key=f"articulation_view::{root_path}")
            except Exception as exc:
                self._warn_once(
                    f"articulation-binding-create-failed-{root_path}",
                    "[OvPhysxSceneDataProvider] Failed to create ARTICULATION_LINK_* bindings for %s: %s",
                    root_path,
                    exc,
                )

    def _get_binding(self, tensor_type: int):
        """Return the cached scene-wide binding for ``tensor_type`` or ``None`` if unavailable."""
        return self._bindings.get(tensor_type)

    def _split_env_relative_path(self, path: str) -> tuple[int | None, str]:
        """Extract ``(env_id, relative_path)`` from a prim path.

        Args:
            path: Full prim path, e.g. ``/World/envs/env_3/Robot/link_a``.

        Returns:
            Tuple ``(env_id, relative_path)``. ``env_id`` is ``None`` when the
            path is not under ``/World/envs/env_<i>``.
        """
        match = re.search(r"/World/envs/env_(\d+)(/.*)", path)
        return (int(match.group(1)), match.group(2)) if match else (None, path)

    def _cache_view_index_map(self, binding, key: str) -> None:
        """Build a Newton-index → binding-row reorder tensor for ``key``.

        The binding exposes ``prim_paths`` in pattern-match (binding-row) order.
        Newton bodies are ordered by ``self._rigid_body_paths``. This helper
        builds a tensor where entry ``i`` holds the binding row for Newton body
        ``i``, or ``-1`` when the body is not owned by this binding (e.g. a body
        path belonging to a different articulation).

        Unlike the PhysX equivalent (which writes the tensor only when every body resolves),
        OVPhysX allows partial coverage because multiple bindings (rigid + per-articulation)
        each own a subset of bodies; consumers mask ``view_idx >= 0`` to drop unresolved rows.

        Args:
            binding: ovphysx ``TensorBinding`` exposing a ``prim_paths`` attribute.
            key: Cache key (``"rigid_body_view"`` or ``f"articulation_view::{root_path}"``).
        """
        prim_paths = getattr(binding, "prim_paths", None)
        if not prim_paths or not self._rigid_body_paths:
            return
        view_map: dict[tuple[int | None, str], int] = {}
        for view_idx, path in enumerate(prim_paths):
            env_id, rel = self._split_env_relative_path(path)
            view_map[(env_id, rel)] = view_idx
        order: list[int] = []
        for body_idx, path in enumerate(self._rigid_body_paths):
            env_id, rel = self._split_env_relative_path(path)
            view_idx = view_map.get((env_id, rel))
            if view_idx is None:
                view_idx = view_map.get((None, rel))
            order.append(view_idx if view_idx is not None else -1)
        self._view_order_tensors[key] = torch.tensor(order, dtype=torch.long, device=self._device)

    # ---- Pose read pipeline --------------------------------------------------------------

    def _apply_rigid_binding(self, positions, orientations, covered) -> int:
        """Read free-rigid-body poses from ``TT.RIGID_BODY_POSE`` into the merge buffers.

        Args:
            positions: ``(num_bodies, 3)`` torch buffer to fill.
            orientations: ``(num_bodies, 4)`` torch buffer to fill (xyzw).
            covered: ``(num_bodies,)`` bool mask marking filled rows.

        Returns:
            Number of rows filled.
        """
        from isaaclab_ovphysx import tensor_types as TT

        binding = self._bindings.get(TT.RIGID_BODY_POSE)
        if binding is None:
            return 0
        order_t = self._view_order_tensors.get("rigid_body_view")
        if order_t is None:
            return 0
        try:
            pose = wp.to_torch(binding.read())  # [N, 7]
        except Exception as exc:
            self._warn_once(
                "rigid-binding-read-failed",
                "[OvPhysxSceneDataProvider] RIGID_BODY_POSE read failed: %s",
                exc,
            )
            return 0
        pos = pose[:, :3].to(device=self._device, dtype=torch.float32)
        quat = pose[:, 3:7].to(device=self._device, dtype=torch.float32)
        uncovered = ~covered
        if not uncovered.any():
            return 0
        newton_idx = uncovered.nonzero(as_tuple=True)[0]
        view_idx = order_t[newton_idx]
        mask = view_idx >= 0
        if not mask.any():
            return 0
        sel_newton = newton_idx[mask]
        sel_view = view_idx[mask]
        positions[sel_newton] = pos[sel_view]
        orientations[sel_newton] = quat[sel_view]
        covered[sel_newton] = True
        return int(sel_newton.numel())

    def _apply_articulation_bindings(self, positions, orientations, covered) -> int:
        """Read per-articulation link poses from ``TT.LINK_POSE`` bindings.

        Args:
            positions: ``(num_bodies, 3)`` torch buffer to fill.
            orientations: ``(num_bodies, 4)`` torch buffer to fill (xyzw).
            covered: ``(num_bodies,)`` bool mask marking filled rows.

        Returns:
            Number of rows filled across all articulations.
        """
        total = 0
        for entry in self._articulation_link_bindings:
            try:
                pose = wp.to_torch(entry["pose"].read())  # [N, L, 7]
            except Exception as exc:
                self._warn_once(
                    f"articulation-binding-read-failed-{entry['root_path']}",
                    "[OvPhysxSceneDataProvider] LINK_POSE read failed for %s: %s",
                    entry["root_path"],
                    exc,
                )
                continue
            flat = pose.reshape(-1, 7).to(device=self._device, dtype=torch.float32)
            order_t = self._view_order_tensors.get(f"articulation_view::{entry['root_path']}")
            if order_t is None:
                continue
            uncovered = ~covered
            if not uncovered.any():
                continue
            newton_idx = uncovered.nonzero(as_tuple=True)[0]
            view_idx = order_t[newton_idx]
            # Some entries in order_t are ``-1`` for body rows not owned by this binding.
            mask = view_idx >= 0
            if not mask.any():
                continue
            sel_newton = newton_idx[mask]
            sel_view = view_idx[mask]
            positions[sel_newton] = flat[sel_view, :3]
            orientations[sel_newton] = flat[sel_view, 3:7]
            covered[sel_newton] = True
            total += int(sel_newton.numel())
        return total

    def _apply_xform_poses(self, positions, orientations, covered, xform_mask) -> int:
        """Fill remaining body poses using :class:`~isaaclab.sim.views.FrameView` (USD).

        Mirrors :meth:`isaaclab_physx.scene_data_providers.PhysxSceneDataProvider._apply_xform_poses`
        exactly — kept inline rather than imported to keep the OVPhysX module free of
        ``isaaclab_physx`` imports.

        Args:
            positions: ``(num_bodies, 3)`` torch buffer to fill.
            orientations: ``(num_bodies, 4)`` torch buffer to fill (xyzw).
            covered: ``(num_bodies,)`` bool mask marking filled rows.
            xform_mask: ``(num_bodies,)`` bool mask marking rows filled via FrameView.

        Returns:
            Number of rows filled.
        """
        from isaaclab.sim.views import FrameView

        uncovered = torch.where(~covered)[0].cpu().tolist()
        if not uncovered:
            return 0
        count = 0
        for idx in uncovered:
            path = self._rigid_body_paths[idx]
            try:
                if path not in self._xform_views:
                    self._xform_views[path] = FrameView(
                        path, device=self._device, stage=self._stage, validate_xform_ops=False
                    )
                pos_w, quat_w = self._xform_views[path].get_world_poses()
                if pos_w is not None and quat_w is not None:
                    positions[idx] = pos_w.torch.to(device=self._device, dtype=torch.float32).squeeze()
                    orientations[idx] = quat_w.torch.to(device=self._device, dtype=torch.float32).squeeze()
                    covered[idx] = True
                    xform_mask[idx] = True
                    count += 1
            except Exception:
                self._xform_view_failures.add(path)
                continue
        if self._xform_view_failures:
            self._warn_once(
                "xform-fallback-failures",
                "[OvPhysxSceneDataProvider] XformPrimView reads failed for %d body paths.",
                len(self._xform_view_failures),
                level=logging.DEBUG,
            )
        return count

    def _read_poses_from_best_source(self):
        """Merge pose data from rigid + articulation bindings and FrameView fallback.

        Returns:
            ``(positions, orientations, source, xform_mask)`` on success, ``None`` otherwise.
        """
        if self._newton_state is None or not self._rigid_body_paths:
            return None
        num_bodies = len(self._rigid_body_paths)
        if num_bodies != self._newton_state.body_q.shape[0]:
            self._warn_once(
                "body-count-mismatch",
                "[OvPhysxSceneDataProvider] Body count mismatch: paths=%d, state=%d",
                num_bodies,
                int(self._newton_state.body_q.shape[0]),
            )
            return None

        if num_bodies != self._pose_buf_num_bodies or self._positions_buf is None:
            self._pose_buf_num_bodies = num_bodies
            self._positions_buf = torch.zeros((num_bodies, 3), dtype=torch.float32, device=self._device)
            self._orientations_buf = torch.zeros((num_bodies, 4), dtype=torch.float32, device=self._device)
            self._covered_buf = torch.zeros(num_bodies, dtype=torch.bool, device=self._device)
            self._xform_mask_buf = torch.zeros(num_bodies, dtype=torch.bool, device=self._device)
        else:
            self._covered_buf.zero_()
            self._xform_mask_buf.zero_()

        positions = self._positions_buf
        orientations = self._orientations_buf
        covered = self._covered_buf
        xform_mask = self._xform_mask_buf

        rigid_count = self._apply_rigid_binding(positions, orientations, covered)
        articulation_count = self._apply_articulation_bindings(positions, orientations, covered)
        xform_count = self._apply_xform_poses(positions, orientations, covered, xform_mask)

        if not covered.all():
            self._warn_once(
                "pose-read-incomplete",
                "[OvPhysxSceneDataProvider] Failed to read %d/%d body poses.",
                int((~covered).sum().item()),
                num_bodies,
            )
            return None

        active = sum([rigid_count > 0, articulation_count > 0, xform_count > 0])
        source = (
            "merged"
            if active > 1
            else ("rigid_body" if rigid_count else ("articulation_links" if articulation_count else "xform_view"))
        )
        return positions, orientations, source, xform_mask

    # ---- Public provider API (skeleton — most methods filled in by later tasks) -----------

    def update(self) -> None:
        """Sync OVPhysX body transforms into the full Newton state.

        Reads body poses from the rigid + articulation bindings (with FrameView
        fallback) and writes them into ``newton_state.body_q`` via a single
        Warp kernel launch.
        """
        if not self._needs_newton_sync or self._newton_state is None:
            return
        try:
            self._refresh_newton_model_if_needed()
            # Bindings may be deferred if the ovphysx runtime was not ready at __init__.
            if not self._bindings and not self._articulation_link_bindings:
                self._setup_scene_bindings()
            result = self._read_poses_from_best_source()
            if result is None:
                return
            positions, orientations, _, _ = result
            positions_wp = wp.from_torch(positions.reshape(-1, 3), dtype=wp.vec3)
            orientations_wp = wp.from_torch(orientations.reshape(-1, 4), dtype=wp.quatf)
            if positions_wp.shape[0] != self._newton_state.body_q.shape[0]:
                return
            wp.launch(
                _set_body_q_kernel,
                dim=positions_wp.shape[0],
                inputs=[positions_wp, orientations_wp, self._newton_state.body_q],
                device=self._device,
            )
        except Exception as exc:
            self._warn_once(
                "newton-sync-update-failed",
                "[OvPhysxSceneDataProvider] Failed to sync transforms to Newton state: %s",
                exc,
            )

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
        """Return merged body transforms from ovphysx + FrameView reads.

        Returns:
            ``{"positions": Tensor[N, 3], "orientations": Tensor[N, 4]}`` (xyzw quaternion),
            or ``None`` when no source produced poses for every body.
        """
        try:
            result = self._read_poses_from_best_source()
            if result is None:
                return None
            positions, orientations, _, _ = result
            return {"positions": positions, "orientations": orientations}
        except Exception as exc:
            self._warn_once(
                "get-transforms-failed",
                "[OvPhysxSceneDataProvider] get_transforms() failed: %s",
                exc,
            )
            return None

    def get_velocities(self) -> dict[str, Any] | None:
        """Return linear/angular velocities aggregated across bindings.

        Reads ``TT.RIGID_BODY_VELOCITY`` (when present) and each articulation's
        ``TT.LINK_VELOCITY`` (when present) and concatenates the rows in
        binding pattern-match order (rigid first, then per-articulation).
        The output is NOT reordered into Newton body order — visualizers
        that need that alignment should apply ``_view_order_tensors``
        themselves. Falls back to ``None`` if no source is available.

        Returns:
            ``{"linear": Tensor[N, 3], "angular": Tensor[N, 3], "source": str}``,
            or ``None`` when no velocity binding exists.
        """
        from isaaclab_ovphysx import tensor_types as TT

        rigid = self._bindings.get(TT.RIGID_BODY_VELOCITY)
        sources = []
        if rigid is not None:
            try:
                vel = wp.to_torch(rigid.read())  # [N, 6]
                sources.append(("rigid_body", vel))
            except Exception as exc:
                self._warn_once(
                    "rigid-velocity-read-failed",
                    "[OvPhysxSceneDataProvider] RIGID_BODY_VELOCITY read failed: %s",
                    exc,
                )
        for entry in self._articulation_link_bindings:
            try:
                vel = wp.to_torch(entry["velocity"].read())  # [N, L, 6]
                sources.append((f"articulation::{entry['root_path']}", vel.reshape(-1, 6)))
            except Exception as exc:
                self._warn_once(
                    f"articulation-velocity-read-failed-{entry['root_path']}",
                    "[OvPhysxSceneDataProvider] LINK_VELOCITY read failed for %s: %s",
                    entry["root_path"],
                    exc,
                )

        if not sources:
            return None

        all_vel = torch.cat([v for _, v in sources], dim=0).to(device=self._device, dtype=torch.float32)
        source_label = sources[0][0] if len(sources) == 1 else "merged"
        return {"linear": all_vel[:, :3], "angular": all_vel[:, 3:6], "source": source_label}

    def get_contacts(self) -> dict[str, Any] | None:
        """Return contact data for the OVPhysX provider.

        Returns:
            ``None`` — contacts are not currently implemented in this provider.
        """
        return None

    def get_camera_transforms(self) -> dict[str, Any] | None:
        """Return per-camera, per-env transforms from a USD stage walk.

        Walks the stage breadth-first, treats per-env camera paths
        (``/World/envs/env_<i>/...``) as shared templates so visualizers can query
        one camera path for all env instances, and pulls each prim's world pose via
        :func:`isaaclab.sim.resolve_prim_pose`.

        Returns:
            ``{"order": [str], "positions": [[[x, y, z] | None]], "orientations": [[[x, y, z, w] | None]],
            "num_envs": int}`` or ``None`` when the stage is unavailable.
        """
        if self._stage is None:
            return None

        import isaaclab.sim as isaaclab_sim

        env_pattern = re.compile(r"(?P<root>/World/envs/env_)(?P<id>\d+)(?P<path>/.*)")
        shared_paths: list[str] = []
        instances: dict[str, list[tuple[int, str]]] = {}
        num_envs = -1

        # Breadth-first walk so we discover camera prims across the full stage.
        stage_prims = deque([self._stage.GetPseudoRoot()])
        while stage_prims:
            prim = stage_prims.popleft()
            prim_path = prim.GetPath().pathString

            world_id = 0
            template_path = prim_path
            if match := env_pattern.match(prim_path):
                # Normalize per-env path to a shared template key (env_%d/...) so
                # visualizers can query one camera path for all env instances.
                world_id = int(match.group("id"))
                template_path = match.group("root") + "%d" + match.group("path")
                if world_id > num_envs:
                    num_envs = world_id

            imageable = UsdGeom.Imageable(prim)
            if imageable and imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue

            if prim.IsA(UsdGeom.Camera):
                if template_path not in instances:
                    instances[template_path] = []
                instances[template_path].append((world_id, prim_path))
                if template_path not in shared_paths:
                    shared_paths.append(template_path)

            if hasattr(UsdGeom, "TraverseInstanceProxies"):
                child_prims = prim.GetFilteredChildren(UsdGeom.TraverseInstanceProxies())
            else:
                child_prims = prim.GetChildren()
            if child_prims:
                stage_prims.extend(child_prims)

        num_envs += 1
        positions: list[list[list[float] | None]] = []
        orientations: list[list[list[float] | None]] = []

        for template_path in shared_paths:
            per_world_pos: list[list[float] | None] = [None] * num_envs
            per_world_ori: list[list[float] | None] = [None] * num_envs
            for world_id, prim_path in instances.get(template_path, []):
                if world_id < 0 or world_id >= num_envs:
                    continue
                prim = self._stage.GetPrimAtPath(prim_path)
                if not prim.IsValid():
                    continue
                pos, ori = isaaclab_sim.resolve_prim_pose(prim)
                per_world_pos[world_id] = [float(pos[0]), float(pos[1]), float(pos[2])]
                per_world_ori[world_id] = [float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])]
            positions.append(per_world_pos)
            orientations.append(per_world_ori)

        return {"order": shared_paths, "positions": positions, "orientations": orientations, "num_envs": num_envs}
