"""Transfer motion from a video to an image with Wan2.1-14B on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.video_as_prompt_wan21_14b.infer",
        run_name="__main__",
        alter_sys=True,
    )
