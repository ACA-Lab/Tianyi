"""Allow the LHM mesh exporter to import its CUDA rendering interface."""


class GaussianRasterizationSettings:
    def __init__(self, **settings):
        self.settings = settings


class GaussianRasterizer:
    def __init__(self, **kwargs):
        raise RuntimeError(
            "Use evaluation.hsrd_appearance._render_MLU590 for Gaussian rendering"
        )
