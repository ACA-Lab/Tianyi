"""Generate images with Stable Diffusion 3.5 Medium Turbo on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sd_3_5_medium_turbo.infer",
        run_name="__main__",
        alter_sys=True,
    )
