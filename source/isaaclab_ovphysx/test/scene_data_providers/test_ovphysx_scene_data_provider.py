# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for OvPhysxSceneDataProvider visualizer-facing contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from isaaclab_ovphysx.scene_data_providers import OvPhysxSceneDataProvider


def _stage_with_envs(num_envs: int):
    """USD stage stub exposing ``/World/envs/env_<i>`` children of ``/World/envs``.

    The provider's ``_determine_num_envs_in_scene`` walks ``GetPrimAtPath('/World/envs')``
    then ``GetChildren()`` and parses each child name with the env regex.
    """
    children = [SimpleNamespace(GetName=lambda i=i: f"env_{i}") for i in range(num_envs)]
    envs_prim = SimpleNamespace(IsValid=lambda: True, GetChildren=lambda: children)
    return SimpleNamespace(
        GetPrimAtPath=lambda path: envs_prim if path == "/World/envs" else SimpleNamespace(IsValid=lambda: False)
    )


@pytest.fixture
def stub_provider():
    """Bare provider with default buffer attrs — tests assign stage / context themselves."""
    p = object.__new__(OvPhysxSceneDataProvider)
    p._device = "cpu"
    p._bindings = {}
    p._articulation_link_bindings = []
    p._xform_views = {}
    p._xform_view_failures = set()
    p._view_order_tensors = {}
    p._pose_buf_num_bodies = 0
    p._positions_buf = None
    p._orientations_buf = None
    p._covered_buf = None
    p._xform_mask_buf = None
    p._warned_once = set()
    p._rigid_body_paths = []
    p._rigid_body_view_paths = []
    p._num_envs = None
    p._num_envs_at_last_newton_build = None
    p._newton_model = None
    p._newton_state = None
    return p


def test_metadata_reports_ovphysx_backend(stub_provider):
    """``get_metadata`` returns ``physics_backend='ovphysx'`` and ``num_envs`` from the stage."""
    stub_provider._stage = _stage_with_envs(num_envs=4)
    stub_provider._metadata = {"physics_backend": "ovphysx"}
    md = stub_provider.get_metadata()
    assert md["physics_backend"] == "ovphysx"
    assert md["num_envs"] == 4


def test_get_num_envs_discovers_from_stage(stub_provider):
    """``get_num_envs`` walks ``/World/envs/env_<i>`` and caches the result."""
    stub_provider._stage = _stage_with_envs(num_envs=8)
    assert stub_provider.get_num_envs() == 8
    # Cached: subsequent call uses the cache (covered by the fact that no second walk happens —
    # tested indirectly: returning the same answer is enough for now).
    assert stub_provider.get_num_envs() == 8


def test_get_num_envs_returns_zero_when_stage_lacks_envs(stub_provider):
    """When no ``/World/envs`` prim exists, ``get_num_envs`` returns 0."""
    stub_provider._stage = SimpleNamespace(GetPrimAtPath=lambda path: SimpleNamespace(IsValid=lambda: False))
    assert stub_provider.get_num_envs() == 0


def test_get_newton_model_none_when_sync_disabled(stub_provider):
    """When ``requires_newton_model=False``, ``get_newton_model`` returns ``None``."""
    stub_provider._needs_newton_sync = False
    stub_provider._newton_model = "should-not-be-returned"
    assert stub_provider.get_newton_model() is None


def test_get_newton_model_returns_when_sync_enabled(stub_provider):
    """When sync is enabled, ``get_newton_model`` returns the cached model."""
    stub_provider._needs_newton_sync = True
    stub_provider._newton_model = "the-model"
    assert stub_provider.get_newton_model() == "the-model"


def test_get_contacts_returns_none(stub_provider):
    """Contacts are not implemented; the method returns ``None``."""
    assert stub_provider.get_contacts() is None


import sys

import torch
from isaaclab_ovphysx import tensor_types as TT

from isaaclab.cloner import ClonePlan

PROVIDER_MOD = "isaaclab_ovphysx.scene_data_providers.ovphysx_scene_data_provider"


@pytest.fixture
def newton_stub(monkeypatch):
    """Stub ``isaaclab_newton.cloner.newton_replicate`` and the side-effect helpers.

    Returns a :class:`SimpleNamespace` exposing ``calls`` (recorded kwargs) and
    ``model`` / ``state_obj`` so tests can pre-set what prebuild returns.
    """
    state = SimpleNamespace(
        calls=[],
        model=SimpleNamespace(body_label=[], articulation_label=[]),
        state_obj=object(),
    )

    def _prebuild(**kwargs):
        state.calls.append(dict(kwargs))
        return state.model, state.state_obj

    monkeypatch.setitem(
        sys.modules,
        "isaaclab_newton.cloner.newton_replicate",
        SimpleNamespace(newton_visualizer_prebuild=_prebuild),
    )
    monkeypatch.setattr(f"{PROVIDER_MOD}.UsdGeom.GetStageUpAxis", lambda stage: "Z")
    return state


def test_build_from_clone_plans_populates_provider_state(stub_provider, newton_stub):
    """Building from per-group clone plans sets model, state, and rigid-body paths.

    The provider derives ``(sources, destinations, mask)`` from the clone plans
    without any auxiliary spec object; source paths recover from
    ``dest_template.format(<first env using each prototype>)``.
    """
    newton_stub.model = SimpleNamespace(
        body_label=["/World/envs/env_0/Object/A"],
        articulation_label=["/World/envs/env_0/Robot"],
    )
    plans = {
        "/World/envs/env_{}/Object": ClonePlan(
            dest_template="/World/envs/env_{}/Object",
            prototype_paths=["/World/template/Object/proto_0", "/World/template/Object/proto_1"],
            clone_mask=torch.tensor([[True, False, True, False], [False, True, False, True]], dtype=torch.bool),
        ),
        "/World/envs/env_{}/Robot": ClonePlan(
            dest_template="/World/envs/env_{}/Robot",
            prototype_paths=["/World/template/Robot/proto_0"],
            clone_mask=torch.tensor([[True, True, True, True]], dtype=torch.bool),
        ),
    }
    stub_provider._stage = _stage_with_envs(num_envs=4)
    stub_provider._simulation_context = SimpleNamespace(
        get_clone_plans=lambda: plans,
        physics_manager=type("OvPhysxManager", (), {"__name__": "OvPhysxManager"}),
    )
    stub_provider._needs_newton_sync = True

    stub_provider._build_newton_model_from_clone_plans()

    assert stub_provider._newton_model is newton_stub.model
    assert stub_provider._newton_state is newton_stub.state_obj
    assert stub_provider._rigid_body_paths == ["/World/envs/env_0/Object/A"]
    assert stub_provider._last_newton_model_build_source == "built"
    assert len(newton_stub.calls) == 1
    call = newton_stub.calls[0]
    # Two prototype rows from the Object plan (one per prototype) + one row from the Robot plan.
    assert len(call["sources"]) == 3


def test_build_returns_missing_when_no_clone_plans(stub_provider, newton_stub):
    """An empty clone-plan map logs 'missing' and clears Newton state."""
    stub_provider._stage = _stage_with_envs(num_envs=2)
    stub_provider._simulation_context = SimpleNamespace(
        get_clone_plans=lambda: {},
        physics_manager=type("OvPhysxManager", (), {"__name__": "OvPhysxManager"}),
    )
    stub_provider._needs_newton_sync = True

    stub_provider._build_newton_model_from_clone_plans()

    assert stub_provider._newton_model is None
    assert stub_provider._newton_state is None
    assert stub_provider._last_newton_model_build_source == "missing"


def test_setup_scene_bindings_partitions_rigid_vs_articulation(stub_provider, monkeypatch):
    """``_setup_scene_bindings`` partitions Newton body paths into rigid-body vs articulation roots.

    Rigid-body paths get a single ``TT.RIGID_BODY_POSE`` binding with a wildcard
    pattern. Each distinct articulation root gets its own ``TT.ARTICULATION_LINK_POSE``
    binding.
    """
    # Two free rigid bodies + one articulation (two links under one root).
    stub_provider._rigid_body_paths = [
        "/World/envs/env_0/Cube",
        "/World/envs/env_0/Sphere",
        "/World/envs/env_0/Robot/link_a",
        "/World/envs/env_0/Robot/link_b",
    ]

    monkeypatch.setattr(
        stub_provider,
        "_classify_paths_by_articulation_root",
        lambda paths: (
            ["/World/envs/env_0/Cube", "/World/envs/env_0/Sphere"],
            {"/World/envs/env_0/Robot": ["/World/envs/env_0/Robot/link_a", "/World/envs/env_0/Robot/link_b"]},
        ),
    )

    created_bindings = []

    class FakePhysX:
        def create_tensor_binding(self, pattern, tensor_type):
            b = SimpleNamespace(pattern=pattern, tensor_type=tensor_type, count=2, shape=(2, 7), prim_paths=[])
            created_bindings.append(b)
            return b

    stub_provider._physx = FakePhysX()
    stub_provider._setup_scene_bindings()

    # Two rigid-body bindings (POSE + VELOCITY) + two articulation-link bindings (POSE + VELOCITY).
    assert len(created_bindings) == 4
    assert created_bindings[0].tensor_type == TT.RIGID_BODY_POSE
    assert "env_*" in created_bindings[0].pattern
    assert created_bindings[1].tensor_type == TT.RIGID_BODY_VELOCITY
    assert created_bindings[2].tensor_type == TT.LINK_POSE
    assert created_bindings[3].tensor_type == TT.LINK_VELOCITY


def test_setup_scene_bindings_skips_when_physx_not_ready(stub_provider):
    """``_setup_scene_bindings`` is a no-op when ``OvPhysxManager.get_physx_instance()`` is ``None``.

    This case occurs when the provider is built before the first ``physics.reset()``
    has warmed up the ovphysx runtime.
    """
    # Simulation manager whose get_physx_instance returns None.
    stub_provider._physx = None
    stub_provider._simulation_manager = SimpleNamespace(get_physx_instance=lambda: None)
    stub_provider._rigid_body_paths = ["/World/envs/env_0/Cube"]

    stub_provider._setup_scene_bindings()  # Must not raise.

    assert TT.RIGID_BODY_POSE not in stub_provider._bindings
    assert stub_provider._articulation_link_bindings == []


def test_read_poses_merges_rigid_and_articulation_bindings(stub_provider, monkeypatch):
    """Pose merge reads from rigid + articulation bindings and writes into pre-allocated buffers.

    Bodies neither binding covers fall through to ``_apply_xform_poses`` (stubbed
    to a no-op here — its own coverage lands separately).
    """
    import torch as _t

    stub_provider._rigid_body_paths = [
        "/World/envs/env_0/Cube",
        "/World/envs/env_0/Robot/link_a",
    ]
    stub_provider._newton_state = SimpleNamespace(body_q=_t.zeros((2, 7)))
    stub_provider._needs_newton_sync = True

    def fake_rigid(positions, orientations, covered):
        positions[0] = _t.tensor([1.0, 2.0, 3.0])
        orientations[0] = _t.tensor([0.0, 0.0, 0.0, 1.0])
        covered[0] = True
        return 1

    def fake_articulation(positions, orientations, covered):
        positions[1] = _t.tensor([4.0, 5.0, 6.0])
        orientations[1] = _t.tensor([0.0, 0.0, 0.0, 1.0])
        covered[1] = True
        return 1

    monkeypatch.setattr(stub_provider, "_apply_rigid_binding", fake_rigid)
    monkeypatch.setattr(stub_provider, "_apply_articulation_bindings", fake_articulation)
    monkeypatch.setattr(stub_provider, "_apply_xform_poses", lambda *a, **k: 0)

    result = stub_provider._read_poses_from_best_source()

    assert result is not None
    positions, orientations, source, xform_mask = result
    assert positions.shape == (2, 3)
    assert positions[0].tolist() == [1.0, 2.0, 3.0]
    assert positions[1].tolist() == [4.0, 5.0, 6.0]
    assert source == "merged"


def test_get_transforms_returns_dict_when_merge_succeeds(stub_provider, monkeypatch):
    """``get_transforms`` returns ``{positions, orientations}`` when the merge produces a result."""
    import torch as _t

    positions = _t.tensor([[1.0, 2.0, 3.0]])
    orientations = _t.tensor([[0.0, 0.0, 0.0, 1.0]])
    xform_mask = _t.zeros(1, dtype=_t.bool)
    monkeypatch.setattr(
        stub_provider,
        "_read_poses_from_best_source",
        lambda: (positions, orientations, "rigid_body", xform_mask),
    )
    out = stub_provider.get_transforms()
    assert out is not None
    assert _t.equal(out["positions"], positions)
    assert _t.equal(out["orientations"], orientations)


def test_get_transforms_returns_none_when_merge_fails(stub_provider, monkeypatch):
    """``get_transforms`` returns ``None`` when the merge returns ``None``."""
    monkeypatch.setattr(stub_provider, "_read_poses_from_best_source", lambda: None)
    assert stub_provider.get_transforms() is None


def test_get_velocities_returns_dict_when_rigid_binding_present(stub_provider):
    """``get_velocities`` reads ``TT.RIGID_BODY_VELOCITY`` and splits into linear/angular."""
    import torch as _t
    import warp as _wp

    _wp.init()

    from isaaclab_ovphysx import tensor_types as TT

    vel_torch = _t.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    binding = SimpleNamespace(read=lambda: _wp.from_torch(vel_torch))
    stub_provider._bindings[TT.RIGID_BODY_VELOCITY] = binding

    out = stub_provider.get_velocities()
    assert out is not None
    assert out["linear"].tolist() == [[1.0, 2.0, 3.0]]
    assert out["angular"].tolist() == [[4.0, 5.0, 6.0]]


def test_get_velocities_returns_none_when_no_bindings(stub_provider):
    """``get_velocities`` returns ``None`` when no velocity binding exists."""
    assert stub_provider.get_velocities() is None


def test_cache_view_index_map_aligns_binding_to_newton_order(stub_provider):
    """``_cache_view_index_map`` maps binding row indices to Newton body indices.

    The binding reports its rows in pattern-match order; we reorder by matching prim
    paths against the Newton body label list.
    """
    stub_provider._rigid_body_paths = [
        "/World/envs/env_0/Cube",
        "/World/envs/env_0/Sphere",
    ]
    binding = SimpleNamespace(prim_paths=["/World/envs/env_0/Sphere", "/World/envs/env_0/Cube"])
    stub_provider._cache_view_index_map(binding, key="rigid_body_view")
    order = stub_provider._view_order_tensors["rigid_body_view"]
    # Newton index 0 (Cube) maps to binding row 1; Newton index 1 (Sphere) maps to binding row 0.
    assert order.tolist() == [1, 0]


def test_get_camera_transforms_empty_stage(stub_provider, monkeypatch):
    """Empty stage → ``num_envs=0`` and empty order/positions/orientations lists."""
    from pxr import UsdGeom

    # UsdGeom.Imageable requires a real USD Prim; patch it to return a falsy stub so
    # the visibility branch is skipped for our SimpleNamespace prims.
    monkeypatch.setattr(UsdGeom, "Imageable", lambda prim: None)

    stub_provider._stage = SimpleNamespace(
        GetPseudoRoot=lambda: SimpleNamespace(
            GetPath=lambda: SimpleNamespace(pathString="/"),
            GetChildren=lambda: [],
            GetFilteredChildren=lambda *a, **k: [],
            IsA=lambda *a, **k: False,
        ),
        GetPrimAtPath=lambda path: SimpleNamespace(IsValid=lambda: False),
    )
    out = stub_provider.get_camera_transforms()
    assert out == {"order": [], "positions": [], "orientations": [], "num_envs": 0}


def test_get_camera_transforms_none_when_stage_none(stub_provider):
    """``None`` stage → ``None`` return."""
    stub_provider._stage = None
    assert stub_provider.get_camera_transforms() is None
