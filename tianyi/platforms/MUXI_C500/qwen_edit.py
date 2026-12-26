"""Run the original Qwen Edit LoRA pipelines with C500 attention."""

from importlib import import_module
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def use_pytorch_attention():
    from diffusers.utils import import_utils as diffusers_imports
    from transformers.utils import import_utils as transformers_imports

    # The MACA FlashAttention wheel lacks the wrapper symbols these pipelines import.
    diffusers_imports._flash_attn_available = False
    transformers_imports._flash_attn_2_available = False


def run(model, description):
    use_pytorch_attention()
    infer = import_module(f"tianyi.models.{model}.infer")
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        description,
    )
