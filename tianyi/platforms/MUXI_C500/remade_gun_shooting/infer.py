"""Run the Remade Wan2.1 image-to-video adapter on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.remade_gun_shooting.infer",
        run_name="__main__",
        alter_sys=True,
    )
