"""Generate images with SynthwavePunk v2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.synthwave_punk_v2.infer", run_name="__main__")
