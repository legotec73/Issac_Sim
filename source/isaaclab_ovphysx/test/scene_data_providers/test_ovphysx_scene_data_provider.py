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
    p._view_body_index_map = {}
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
