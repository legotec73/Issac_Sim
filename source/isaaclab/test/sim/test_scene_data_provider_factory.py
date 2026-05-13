# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the SceneDataProvider factory dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from isaaclab.physics.scene_data_provider import SceneDataProvider


def _ctx(manager_name: str) -> SimpleNamespace:
    """Minimal simulation_context stub: only ``physics_manager.__name__`` is read by the factory."""
    return SimpleNamespace(physics_manager=type(manager_name, (), {"__name__": manager_name}))


@pytest.mark.parametrize(
    "manager_name,expected",
    [
        ("PhysxManager", "physx"),
        ("NewtonManager", "newton"),
        ("OvPhysxManager", "ovphysx"),
        ("OVPHYSXManager", "ovphysx"),
    ],
)
def test_get_backend_dispatch(manager_name: str, expected: str) -> None:
    """Factory routes each manager name to the right backend key.

    The regression this protects against: the previous substring check
    ``"physx" in "ovphysxmanager"`` matched first, routing ovphysx to the
    physx backend.
    """
    assert SceneDataProvider._get_backend(stage=None, simulation_context=_ctx(manager_name)) == expected


def test_get_backend_unknown_raises() -> None:
    """An unknown manager name raises :class:`ValueError`."""
    with pytest.raises(ValueError, match="Unknown physics manager"):
        SceneDataProvider._get_backend(stage=None, simulation_context=_ctx("MujocoManager"))
