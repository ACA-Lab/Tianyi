"""Generate images with BracingEvoMix v1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.bracing_evo_mix_v1.infer", run_name="__main__")
