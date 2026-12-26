"""Run RomixERR LoRA for Z-Image-Turbo on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.romixerr_z_image_turbo_lora.infer", run_name="__main__")
