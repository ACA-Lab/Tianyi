"""Generate 256 × 256 anime faces with the unconditional DDPM on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.fewshot_anime_face_ddpm.infer",
        run_name="__main__",
        alter_sys=True,
    )
