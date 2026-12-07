"""Run the shared model inference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sana_sprint_0_6b_teacher.infer",
        run_name="__main__",
        alter_sys=True,
    )
