"""Generate aurora images with Diffusion Aurora 256 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.diffusion_aurora_256.infer", run_name="__main__", alter_sys=True
    )
