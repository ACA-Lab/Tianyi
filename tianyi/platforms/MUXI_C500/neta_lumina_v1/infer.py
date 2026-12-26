"""Generate images with the Neta Lumina v1.0 workflow on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.neta_lumina_v1.infer", run_name="__main__", alter_sys=True
    )
