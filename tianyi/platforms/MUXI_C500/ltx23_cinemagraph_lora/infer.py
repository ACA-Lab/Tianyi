"""Animate a still image with LTX-2.3 Cinemagraph LoRA on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = "/usr/bin/ffmpeg"
    run_module("tianyi.models.ltx23_cinemagraph_lora.infer", run_name="__main__")
