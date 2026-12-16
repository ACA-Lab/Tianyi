"""Generate impressionist paintings with the FLUX Claude Monet LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.openfree_flux_claude_monet.infer", run_name="__main__")
