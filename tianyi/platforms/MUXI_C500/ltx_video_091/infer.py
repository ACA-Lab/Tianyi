"""Generate video with Lightricks LTX-Video 0.9.1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.ltx_video_091.infer", run_name="__main__")
