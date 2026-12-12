"""Run ControlNet 1.1 SD 1.5 Anime Lineart on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.controlnet_sd15_lineart_anime_toonout25.infer",
        run_name="__main__",
        alter_sys=True,
    )
