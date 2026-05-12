Added
^^^^^

* Added an HDR output (:attr:`~isaaclab.renderers.RenderBufferKind.RGB_HDR`) to :class:`~isaaclab_physx.renderers.IsaacRtxRenderer`, sourced from the Replicator ``HdrColor`` annotator when a camera enables a wrapper-side ISP.
* Added a :meth:`~isaaclab.renderers.BaseRenderer.prepare_cameras` override on :class:`~isaaclab_physx.renderers.IsaacRtxRenderer` that authors a neutral ``OmniRtxCameraExposureAPI_1`` schema on each camera prim so RTX-side tonemapping does not double-process the ISP output.
* Added :class:`~isaaclab_physx.renderers.IsaacRtxRendererCfg`'s :meth:`apply_pre_reset_settings` override to set ``/isaaclab/render/rtx_sensors`` and (when HDR is requested) ``/rtx/rtpt/gaussian/skipTonemapping/enabled``.
