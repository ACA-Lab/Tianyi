"""Generate anime illustrations with ShiratakiMix on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.shirataki_mix.infer", run_name="__main__", alter_sys=True)
