"""Transfer motion from a video to an image with CogVideoX-5B on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.video_as_prompt_cogvideox_5b.infer",
        run_name="__main__",
        alter_sys=True,
    )
