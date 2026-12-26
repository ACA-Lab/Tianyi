"""Generate Pokémon sprite images with DDPM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.pokemon_ddpm_32.infer", run_name="__main__", alter_sys=True
    )
