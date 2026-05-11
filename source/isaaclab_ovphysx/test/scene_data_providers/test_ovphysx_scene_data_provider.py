# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for OvPhysxSceneDataProvider visualizer-facing contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from isaaclab_ovphysx.scene_data_providers import OvPhysxSceneDataProvider

from isaaclab.physics.scene_data_requirements import SceneDataRequirement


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


def _ctx(num_envs: int, *, requires_newton_model: bool = False) -> SimpleNamespace:
    """SimulationContext stub: minimum attrs the provider reads at init."""
    return SimpleNamespace(
        physics_manager=type("OvPhysxManager", (), {"__name__": "OvPhysxManager"}),
        device="cpu",
        get_scene_data_requirements=lambda: SceneDataRequirement(requires_newton_model=requires_newton_model),
        get_clone_plans=lambda: {},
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
