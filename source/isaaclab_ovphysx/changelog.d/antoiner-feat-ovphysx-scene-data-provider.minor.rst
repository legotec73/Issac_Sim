Added
^^^^^

* Added :class:`~isaaclab_ovphysx.scene_data_providers.OvPhysxSceneDataProvider`,
  the OVPhysX-backend implementation of
  :class:`~isaaclab.physics.base_scene_data_provider.BaseSceneDataProvider`.
  Builds a Newton model from the scene's :class:`~isaaclab.cloner.ClonePlan`
  (gated on ``SceneDataRequirement.requires_newton_model``) and syncs ovphysx
  body poses into the Newton state on every ``update()``. Reads body poses
  through ``TT.RIGID_BODY_POSE`` bindings — one binding per distinct RB-prim
  path in env-wildcard form, covering free rigid bodies and articulation
  links uniformly (the wheel's ``RIGID_BODY_POSE`` matcher accepts any prim
  with ``UsdPhysics.RigidBodyAPI``). Velocities come from the parallel
  ``TT.RIGID_BODY_VELOCITY`` bindings. Pre-allocates warp destination
  buffers so per-step ``binding.read(dst)`` calls are allocation-free.
  :class:`~isaaclab.sim.views.FrameView` fallback handles prims without
  ``RigidBodyAPI``. Enables Rerun, Viser, and the native Newton viewport to
  render OVPhysX simulations.
