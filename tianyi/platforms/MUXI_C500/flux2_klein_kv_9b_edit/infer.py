"""Run FLUX.2 Klein KV on two MetaX C500 cards."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.flux2_klein_kv_9b_edit.infer",
        run_name="__main__",
        alter_sys=True,
    )
