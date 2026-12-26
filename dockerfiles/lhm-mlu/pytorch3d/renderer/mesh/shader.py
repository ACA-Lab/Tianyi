"""Import surface for the custom NormalShader subclass; rendering is unused."""

from __future__ import annotations


class ShaderBase:
    def __init__(
        self, device="cpu", cameras=None, lights=None, materials=None, blend_params=None
    ):
        self.device = device
        self.cameras = cameras
        self.lights = lights
        self.materials = materials
        self.blend_params = blend_params

    def forward(self, fragments, meshes, **kwargs):
        raise RuntimeError("This mesh exporter does not implement PyTorch3D shading")
