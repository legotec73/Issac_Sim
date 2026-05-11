Added
^^^^^

* Added :class:`~isaaclab_ovphysx.scene_data_providers.OvPhysxSceneDataProvider`,
  the OVPhysX-backend implementation of
  :class:`~isaaclab.physics.base_scene_data_provider.BaseSceneDataProvider`.
  Builds a Newton model from the scene's per-group :class:`~isaaclab.cloner.ClonePlan`
  map (gated on ``SceneDataRequirement.requires_newton_model``) and syncs
  ovphysx body poses into the Newton state on every ``update()``. Reads
  body poses via ``TT.RIGID_BODY_POSE`` and ``TT.LINK_POSE``
  bindings, with :class:`~isaaclab.sim.views.FrameView` fallback for
  prims neither binding covers. Enables Rerun, Viser, and the native
  Newton viewport to render OVPhysX simulations.
