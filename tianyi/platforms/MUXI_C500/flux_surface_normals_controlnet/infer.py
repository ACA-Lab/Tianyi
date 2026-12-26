"""Generate a FLUX.1-dev image from a surface normal map on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.flux_surface_normals_controlnet.infer", run_name="__main__"
    )
