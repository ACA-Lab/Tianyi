"""Generate coloring-book illustrations with the FLUX LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.renderartist_flux_coloring_book.infer",
        run_name="__main__",
        alter_sys=True,
    )
