"""Renderer interfaces imported by the LHM mesh exporter."""

from __future__ import annotations


class _UnusedRendererComponent:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __call__(self, *args, **kwargs):
        raise RuntimeError("This mesh exporter does not implement PyTorch3D rendering")


class PerspectiveCameras(_UnusedRendererComponent):
    pass


class TexturesVertex(_UnusedRendererComponent):
    pass


class PointLights(_UnusedRendererComponent):
    pass


class DirectionalLights(_UnusedRendererComponent):
    pass


class Materials(_UnusedRendererComponent):
    pass


class RasterizationSettings(_UnusedRendererComponent):
    pass


class MeshRenderer(_UnusedRendererComponent):
    pass


class MeshRendererWithFragments(_UnusedRendererComponent):
    pass


class MeshRasterizer(_UnusedRendererComponent):
    pass


class SoftPhongShader(_UnusedRendererComponent):
    pass
