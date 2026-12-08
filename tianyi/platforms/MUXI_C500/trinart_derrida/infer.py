"""Generate images with TrinArt Derrida Characters v2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.trinart_derrida.infer",
        run_name="__main__",
        alter_sys=True,
    )
