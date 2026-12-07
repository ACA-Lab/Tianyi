"""Score images and texts with SigLIP SO400M/14 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.siglip_so400m_384.infer", run_name="__main__", alter_sys=True
    )
