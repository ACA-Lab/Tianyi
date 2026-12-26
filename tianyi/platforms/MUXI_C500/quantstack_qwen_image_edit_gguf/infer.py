"""Run QuantStack Qwen-Image-Edit GGUF image editing on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.quantstack_qwen_image_edit_gguf.infer",
        run_name="__main__",
        alter_sys=True,
    )
