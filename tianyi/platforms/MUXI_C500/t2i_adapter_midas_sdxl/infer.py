"""Guide SDXL with the depth estimated from a reference image on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.t2i_adapter_midas_sdxl.infer",
        run_name="__main__",
        alter_sys=True,
    )
