"""Generate images with Lumina-Next T2I on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.lumina_next_t2i.infer", run_name="__main__", alter_sys=True
    )
