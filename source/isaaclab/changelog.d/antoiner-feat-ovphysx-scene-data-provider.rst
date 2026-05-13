Fixed
^^^^^

* Fixed :class:`~isaaclab.physics.scene_data_provider.SceneDataProvider`
  factory dispatch routing the OVPhysX backend to PhysX because the
  substring check ``"physx" in "ovphysxmanager"`` matched first. The
  factory now checks ``"ovphysx"`` ahead of ``"physx"`` and registers
  ``OvPhysxSceneDataProvider`` in ``_backend_class_names``.
