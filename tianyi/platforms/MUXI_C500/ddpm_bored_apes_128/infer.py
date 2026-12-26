"""Generate unconditional Bored Apes DDPM samples on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.ddpm_bored_apes_128.infer", run_name="__main__", alter_sys=True
    )
