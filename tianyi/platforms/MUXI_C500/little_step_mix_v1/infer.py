"""Generate images with LittleStepMix v1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.little_step_mix_v1.infer", run_name="__main__")
