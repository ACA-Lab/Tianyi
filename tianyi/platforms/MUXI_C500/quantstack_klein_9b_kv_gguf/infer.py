"""Edit an image with QuantStack FLUX.2 Klein 9B KV GGUF on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.quantstack_klein_9b_kv_gguf.infer",
        run_name="__main__",
    )
