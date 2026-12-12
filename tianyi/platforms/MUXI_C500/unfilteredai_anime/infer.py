"""Generate images with UnfilteredAI NSFW-GEN Anime on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.unfilteredai_anime.infer", run_name="__main__")
