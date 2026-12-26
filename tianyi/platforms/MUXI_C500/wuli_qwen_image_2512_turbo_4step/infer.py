"""Run Wuli Qwen-Image-2512 Turbo 4-step on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.wuli_qwen_image_2512_turbo_4step.infer",
        run_name="__main__",
        alter_sys=True,
    )
