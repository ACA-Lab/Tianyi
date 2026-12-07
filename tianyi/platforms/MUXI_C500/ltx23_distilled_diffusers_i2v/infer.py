"""Generate LTX-2.3 Distilled image-conditioned video on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.ltx23_distilled_diffusers_i2v.infer",
        run_name="__main__",
        alter_sys=True,
    )
