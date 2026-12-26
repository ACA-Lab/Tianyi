"""Generate 32 × 32 Whywexist111 butterfly images on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.whywexist111_butterflies_32.infer",
        run_name="__main__",
        alter_sys=True,
    )
