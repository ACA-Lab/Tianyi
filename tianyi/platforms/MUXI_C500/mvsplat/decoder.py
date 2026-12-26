"""Connect MVSplat's decoder to the C500 Gaussian rasterizer."""

from types import SimpleNamespace

from .rasterize import forward

GaussianRasterizationSettings = SimpleNamespace


class GaussianRasterizer:
    def __init__(self, settings):
        self.settings = settings

    def __call__(
        self, *, means3D, means2D, shs, colors_precomp, opacities, cov3D_precomp
    ):
        settings = self.settings
        image = forward(
            viewmatrix=settings.viewmatrix.contiguous(),
            projmatrix=settings.projmatrix.contiguous(),
            campos=settings.campos.contiguous(),
            image_height=settings.image_height,
            image_width=settings.image_width,
            tanfovx=float(settings.tanfovx),
            tanfovy=float(settings.tanfovy),
            means3d=means3D.contiguous(),
            shs=shs.contiguous() if shs is not None else None,
            colors_precomp=colors_precomp,
            opacities=opacities.squeeze(-1).contiguous(),
            cov3d_precomp=cov3D_precomp.contiguous(),
            background=settings.bg.contiguous(),
            sh_degree=settings.sh_degree,
        )
        return image, None
