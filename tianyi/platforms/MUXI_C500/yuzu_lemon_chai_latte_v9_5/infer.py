"""Generate images with Yuzu Lemon Chai Latte v9.5 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.yuzu_lemon_chai_latte_v9_5.infer",
        run_name="__main__",
        alter_sys=True,
    )
