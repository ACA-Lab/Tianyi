"""Generate Yi syllable glyphs on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.yi_syllable_diffusion.infer", run_name="__main__", alter_sys=True
    )
