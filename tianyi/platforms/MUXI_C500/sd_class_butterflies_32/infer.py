"""Generate SD Class Butterflies 32 samples on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sd_class_butterflies_32.infer",
        run_name="__main__",
        alter_sys=True,
    )
