"""Generate SANA-Video 2B clips on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sana_video_2b_480p.infer", run_name="__main__", alter_sys=True
    )
