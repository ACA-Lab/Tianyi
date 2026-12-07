"""Generate 64-pixel images with the published DDPM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.sd_class_pokemon_64.infer", run_name="__main__", alter_sys=True
    )
