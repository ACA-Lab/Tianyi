"""Generate butterfly images with Volodymyr's DDPM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.volodymyr_butterfly_ddpm.infer",
        run_name="__main__",
        alter_sys=True,
    )
