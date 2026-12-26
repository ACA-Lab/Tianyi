"""Generate faces with DDPO Aesthetic CelebA-HQ on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.ddpo_aesthetic_celebahq.infer",
        run_name="__main__",
        alter_sys=True,
    )
