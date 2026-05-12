Added
^^^^^

* Added an HDR output (:attr:`~isaaclab.renderers.RenderBufferKind.RGB_HDR`) to :class:`~isaaclab_ov.renderers.OVRTXRenderer`, sourced from the OVRTX HDR render var when a camera enables a wrapper-side ISP.
* Added a :meth:`~isaaclab.renderers.BaseRenderer.prepare_cameras` override on :class:`~isaaclab_ov.renderers.OVRTXRenderer` that authors a neutral ``OmniRtxCameraExposureAPI_1`` schema on each camera prim so RTX-side tonemapping does not double-process the ISP output.
* Added :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`'s :meth:`apply_pre_reset_settings` override to flip ``/rtx/rtpt/gaussian/skipTonemapping/enabled`` when HDR is requested.
