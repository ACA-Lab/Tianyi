"""Generate NAI Anime v1 Curated images on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.nai_anime_v1_curated.infer", run_name="__main__", alter_sys=True
    )
