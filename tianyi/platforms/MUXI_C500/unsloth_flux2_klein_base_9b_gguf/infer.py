"""Run Unsloth FLUX.2 Klein Base 9B GGUF image editing on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.unsloth_flux2_klein_base_9b_gguf.infer",
        run_name="__main__",
        alter_sys=True,
    )
