Added
^^^^^

* Added :class:`~isaaclab.sensors.camera.CameraISP` and :class:`~isaaclab.sensors.camera.CameraPPISPCfg` for a wrapper-side image-signal-processing pipeline that converts the renderer's HDR AOV to LDR RGBA on every render tick.
* Added :class:`~isaaclab.sensors.camera.CameraISPMode` (values ``AUTO_CAMERA`` and ``AUTO_ANY``) and the :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg` field to discover an ISP cfg from a USD ``RenderProduct`` bound to the camera (or anywhere on the stage as a fallback).
* Added :attr:`~isaaclab.renderers.RenderBufferKind.RGB_HDR` to the renderer output contract so backends can advertise a 3-channel float HDR AOV.
* Added :meth:`~isaaclab.renderers.BaseRenderer.prepare_cameras` and :meth:`~isaaclab.renderers.RendererCfg.apply_pre_reset_settings` hooks so backends can author per-camera USD overrides and flip carb settings when the ISP requires HDR output.
* Added :class:`~isaaclab.renderers.CameraRenderSpec`, an immutable description of a tiled camera passed to render backends so they no longer hold a reference to the camera sensor instance.
