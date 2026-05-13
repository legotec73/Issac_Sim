# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for OvPhysxSceneDataProvider visualizer-facing contracts."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from isaaclab_ovphysx import tensor_types as TT
from isaaclab_ovphysx.scene_data_providers import OvPhysxSceneDataProvider

from isaaclab.cloner import ClonePlan

PROVIDER_MOD = "isaaclab_ovphysx.scene_data_providers.ovphysx_scene_data_provider"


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
    p._rigid_bindings = []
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


def test_build_from_clone_plan_populates_provider_state(stub_provider, newton_stub):
    """Building from the scene's :class:`ClonePlan` sets model, state, and rigid-body paths.

    The provider consumes the flat ``(sources, destinations, mask)`` triple directly
    from the plan and forwards it to ``newton_visualizer_prebuild`` without any
    auxiliary spec object.
    """
    newton_stub.model = SimpleNamespace(
        body_label=["/World/envs/env_0/Object/A"],
        articulation_label=["/World/envs/env_0/Robot"],
    )
    plan = ClonePlan(
        sources=(
            "/World/envs/env_0/Object",
            "/World/envs/env_1/Object",
            "/World/envs/env_0/Robot",
        ),
        destinations=(
            "/World/envs/env_{}/Object",
            "/World/envs/env_{}/Object",
            "/World/envs/env_{}/Robot",
        ),
        clone_mask=torch.tensor(
            [
                [True, False, True, False],
                [False, True, False, True],
                [True, True, True, True],
            ],
            dtype=torch.bool,
        ),
    )
    stub_provider._stage = _stage_with_envs(num_envs=4)
    stub_provider._simulation_context = SimpleNamespace(
        get_clone_plan=lambda: plan,
        physics_manager=type("OvPhysxManager", (), {"__name__": "OvPhysxManager"}),
    )
    stub_provider._needs_newton_sync = True

    stub_provider._build_newton_model_from_clone_plan()

    assert stub_provider._newton_model is newton_stub.model
    assert stub_provider._newton_state is newton_stub.state_obj
    assert stub_provider._rigid_body_paths == ["/World/envs/env_0/Object/A"]
    assert stub_provider._last_newton_model_build_source == "built"
    assert len(newton_stub.calls) == 1
    call = newton_stub.calls[0]
    # All three source rows have at least one True column, so none are dropped.
    assert len(call["sources"]) == 3


def test_build_returns_missing_when_no_clone_plan(stub_provider, newton_stub):
    """A missing clone plan logs 'missing' and clears Newton state."""
    stub_provider._stage = _stage_with_envs(num_envs=2)
    stub_provider._simulation_context = SimpleNamespace(
        get_clone_plan=lambda: None,
        physics_manager=type("OvPhysxManager", (), {"__name__": "OvPhysxManager"}),
    )
    stub_provider._needs_newton_sync = True

    stub_provider._build_newton_model_from_clone_plan()

    assert stub_provider._newton_model is None
    assert stub_provider._newton_state is None
    assert stub_provider._last_newton_model_build_source == "missing"


def test_setup_scene_bindings_one_per_distinct_rigid_path(stub_provider, monkeypatch):
    """Each distinct RB-prim path (in env-wildcard form) produces one pose+velocity binding pair.

    Newton body paths flow through a ``UsdPhysics.RigidBodyAPI`` filter then through
    ``_wildcard_env_paths`` for env-* dedup. For two free rigid bodies + two articulation
    links sharing one articulation root, that yields four distinct wildcard patterns
    (one per body relative-path), so four entries on ``_rigid_bindings``.
    """
    stub_provider._rigid_body_paths = [
        "/World/envs/env_0/Cube",
        "/World/envs/env_0/Sphere",
        "/World/envs/env_0/Robot/link_a",
        "/World/envs/env_0/Robot/link_b",
    ]
    stub_provider._rigid_body_view_paths = list(stub_provider._rigid_body_paths)

    # Stage stub: every Newton body path has RigidBodyAPI.
    def fake_prim(path):
        return SimpleNamespace(IsValid=lambda: True, HasAPI=lambda api: True)

    stub_provider._stage = SimpleNamespace(GetPrimAtPath=fake_prim)

    created = []

    class FakePhysX:
        def create_tensor_binding(self, pattern, tensor_type):
            shape = (1, 7) if "POSE" in tensor_type.name else (1, 6)
            b = SimpleNamespace(pattern=pattern, tensor_type=tensor_type, shape=shape, prim_paths=[])
            created.append(b)
            return b

    stub_provider._physx = FakePhysX()
    monkeypatch.setattr(stub_provider, "_cache_view_index_map", lambda *a, **k: None)
    stub_provider._setup_scene_bindings()

    # Four distinct body paths -> four pose bindings + four velocity bindings = 8 total.
    assert len(created) == 8
    pose_types = {b.tensor_type for b in created if b.tensor_type == TT.RIGID_BODY_POSE}
    vel_types = {b.tensor_type for b in created if b.tensor_type == TT.RIGID_BODY_VELOCITY}
    assert pose_types == {TT.RIGID_BODY_POSE}
    assert vel_types == {TT.RIGID_BODY_VELOCITY}
    # All patterns use the env_* wildcard form.
    assert all("env_*" in b.pattern for b in created)
    # _rigid_bindings has four entries (one per pattern).
    assert len(stub_provider._rigid_bindings) == 4


def test_setup_scene_bindings_skips_when_physx_not_ready(stub_provider):
    """``_setup_scene_bindings`` is a no-op when ``OvPhysxManager.get_physx_instance()`` is ``None``.

    This case occurs when the provider is built before the first ``physics.reset()``
    has warmed up the ovphysx runtime.
    """
    stub_provider._physx = None
    stub_provider._simulation_manager = SimpleNamespace(get_physx_instance=lambda: None)
    stub_provider._rigid_body_paths = ["/World/envs/env_0/Cube"]

    stub_provider._setup_scene_bindings()  # Must not raise.

    assert stub_provider._rigid_bindings == []


def test_read_poses_merges_rigid_and_xform(stub_provider, monkeypatch):
    """Pose merge fills rows from the rigid worker first, then ``_apply_xform_poses``.

    Confirms the orchestrator's source-label logic when both workers contribute.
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

    def fake_xform(positions, orientations, covered, xform_mask):
        positions[1] = _t.tensor([4.0, 5.0, 6.0])
        orientations[1] = _t.tensor([0.0, 0.0, 0.0, 1.0])
        covered[1] = True
        xform_mask[1] = True
        return 1

    monkeypatch.setattr(stub_provider, "_apply_rigid_binding", fake_rigid)
    monkeypatch.setattr(stub_provider, "_apply_xform_poses", fake_xform)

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


def test_get_velocities_returns_dict_when_rigid_bindings_present(stub_provider):
    """``get_velocities`` concatenates per-pattern ``RIGID_BODY_VELOCITY`` reads.

    Stubs one entry on ``_rigid_bindings``: ``binding.read(dst)`` writes known
    values into the pre-allocated warp buffer, and ``get_velocities`` returns
    the linear/angular split.
    """
    import torch as _t
    import warp as _wp

    _wp.init()

    expected = _t.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    vel_buf = _wp.zeros((1, 6), dtype=_wp.float32, device="cpu")

    def fake_read(dst):
        # Copy expected values into the pre-allocated buffer the provider passes in.
        _wp.copy(dst, _wp.from_torch(expected, dtype=_wp.float32))

    binding = SimpleNamespace(read=fake_read)
    stub_provider._rigid_bindings = [
        {
            "pattern": "/World/envs/env_*/Cube",
            "pose": None,
            "velocity": binding,
            "pose_buf": None,
            "vel_buf": vel_buf,
            "view_key": "",
        },
    ]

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


def test_build_from_clone_plan_skips_unused_source_rows(stub_provider, newton_stub):
    """All-False mask rows are dropped so prebuild only sees populated prototypes.

    Mirrors the PhysX contract test ``test_build_from_clone_plan_populates_provider_state``:
    when ``num_prototypes > num_envs`` (or a prototype simply isn't used), the
    corresponding row is all False and must be skipped before ``prebuild`` is
    called.
    """
    newton_stub.model = SimpleNamespace(
        body_label=["/World/envs/env_0/Object/A"],
        articulation_label=[],
    )
    plan = ClonePlan(
        sources=(
            "/World/envs/env_0/Object",
            "/World/envs/env_1/Object",
            "/World/envs/env_0/Unused",  # mask row is all False -> must be dropped.
        ),
        destinations=(
            "/World/envs/env_{}/Object",
            "/World/envs/env_{}/Object",
            "/World/envs/env_{}/Unused",
        ),
        clone_mask=torch.tensor(
            [
                [True, False, True, False],
                [False, True, False, True],
                [False, False, False, False],  # unused row.
            ],
            dtype=torch.bool,
        ),
    )
    stub_provider._stage = _stage_with_envs(num_envs=4)
    stub_provider._simulation_context = SimpleNamespace(
        get_clone_plan=lambda: plan,
        physics_manager=type("OvPhysxManager", (), {"__name__": "OvPhysxManager"}),
    )
    stub_provider._needs_newton_sync = True

    stub_provider._build_newton_model_from_clone_plan()

    assert stub_provider._last_newton_model_build_source == "built"
    call = newton_stub.calls[0]
    # The all-False row is dropped -> 2 sources, not 3.
    assert len(call["sources"]) == 2
    assert "/World/envs/env_0/Unused" not in call["sources"]


def test_build_from_clone_plan_uses_destination_template_for_env_lookup(stub_provider, newton_stub):
    """Per-env position lookup uses the first destination's template prefix.

    The provider derives the env-level template from ``destinations[0].split("{}")[0] + "{}"``
    and reads ``xformOp:translate`` off each env prim. Mirrors the PhysX contract test.
    """
    newton_stub.model = SimpleNamespace(body_label=["/World/envs/env_0/Object/A"], articulation_label=[])
    plan = ClonePlan(
        sources=("/World/envs/env_0/Object",),
        destinations=("/World/envs/env_{}/Object",),
        clone_mask=torch.tensor([[True, True]], dtype=torch.bool),
    )

    # Track which env-prim paths the provider asks the stage for.
    asked: list[str] = []

    def fake_get_prim(path: str):
        asked.append(path)
        return SimpleNamespace(IsValid=lambda: False)

    stub_provider._stage = SimpleNamespace(GetPrimAtPath=fake_get_prim)
    stub_provider._simulation_context = SimpleNamespace(
        get_clone_plan=lambda: plan,
        physics_manager=type("OvPhysxManager", (), {"__name__": "OvPhysxManager"}),
    )
    stub_provider._needs_newton_sync = True

    stub_provider._build_newton_model_from_clone_plan()

    # Env-level template is the destination prefix up to the first ``{}``.
    assert "/World/envs/env_0" in asked
    assert "/World/envs/env_1" in asked


def test_read_poses_returns_none_on_body_count_mismatch(stub_provider, monkeypatch):
    """``_read_poses_from_best_source`` short-circuits when ``len(_rigid_body_paths) != body_q.shape[0]``.

    Protects the visualizer from launching the Newton-sync kernel against a
    stale Newton state shape.
    """
    stub_provider._rigid_body_paths = ["/World/envs/env_0/Cube", "/World/envs/env_0/Sphere"]
    # Newton state with WRONG body count.
    stub_provider._newton_state = SimpleNamespace(body_q=torch.zeros((5, 7)))
    stub_provider._needs_newton_sync = True

    result = stub_provider._read_poses_from_best_source()
    assert result is None


def test_apply_rigid_binding_filters_negative_view_indices(stub_provider):
    """``_apply_rigid_binding`` skips rows where the view-order tensor reports ``-1``.

    The ``-1`` sentinel means the binding does not cover that Newton body; the
    body must remain ``covered=False`` and ``positions``/``orientations`` rows
    must remain untouched.
    """
    stub_provider._rigid_body_paths = ["/World/envs/env_0/Cube", "/World/envs/env_0/Sphere"]
    stub_provider._device = "cpu"

    # One binding owns row 0 (Cube). Sphere is unowned -> -1.
    pose_buf = SimpleNamespace()  # not used; binding.read writes into it.
    pose_data = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]])

    class FakeBinding:
        def read(self, dst):
            # Provider passes its pre-allocated buf; we just stash the data through to_torch override.
            pass

    binding = FakeBinding()

    # Monkey-patch wp.to_torch via the provider's module to return our pose data.
    import isaaclab_ovphysx.scene_data_providers.ovphysx_scene_data_provider as sdp_mod

    original_to_torch = sdp_mod.wp.to_torch
    sdp_mod.wp.to_torch = lambda buf: pose_data  # noqa: E731

    try:
        stub_provider._rigid_bindings = [
            {
                "pattern": "/World/envs/env_*/Cube",
                "pose": binding,
                "velocity": None,
                "pose_buf": pose_buf,
                "vel_buf": None,
                "view_key": "rigid_view::cube",
            }
        ]
        # Cube -> row 0; Sphere -> -1 (this binding doesn't own Sphere).
        stub_provider._view_order_tensors = {
            "rigid_view::cube": torch.tensor([0, -1], dtype=torch.long),
        }

        positions = torch.zeros((2, 3))
        orientations = torch.zeros((2, 4))
        covered = torch.zeros(2, dtype=torch.bool)

        filled = stub_provider._apply_rigid_binding(positions, orientations, covered)

        assert filled == 1
        # Cube row filled.
        assert positions[0].tolist() == [1.0, 2.0, 3.0]
        assert covered[0].item() is True
        # Sphere row untouched.
        assert positions[1].tolist() == [0.0, 0.0, 0.0]
        assert covered[1].item() is False
    finally:
        sdp_mod.wp.to_torch = original_to_torch


def test_get_velocities_returns_none_on_partial_failure(stub_provider):
    """``get_velocities`` returns ``None`` if any binding read fails.

    Partial concatenation would silently shift the row ordering relative to the
    documented ``prim_paths`` correspondence — the caller cannot detect the
    drift. We surface failure explicitly instead.
    """
    import warp as _wp

    _wp.init()
    good_buf = _wp.zeros((1, 6), dtype=_wp.float32, device="cpu")
    bad_buf = _wp.zeros((1, 6), dtype=_wp.float32, device="cpu")

    def good_read(dst):
        pass

    def bad_read(dst):
        raise RuntimeError("simulated wheel-side read failure")

    stub_provider._rigid_bindings = [
        {
            "pattern": "/World/envs/env_*/Cube",
            "pose": None,
            "velocity": SimpleNamespace(read=good_read),
            "pose_buf": None,
            "vel_buf": good_buf,
            "view_key": "rigid_view::cube",
        },
        {
            "pattern": "/World/envs/env_*/Pole",
            "pose": None,
            "velocity": SimpleNamespace(read=bad_read),
            "pose_buf": None,
            "vel_buf": bad_buf,
            "view_key": "rigid_view::pole",
        },
    ]

    assert stub_provider.get_velocities() is None
