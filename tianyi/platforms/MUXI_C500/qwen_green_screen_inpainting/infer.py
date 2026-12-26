"""Apply the Ostris full-frame inpainting mask on MetaX C500."""

from functools import partial
from pathlib import Path

from diffusers import QwenImageEditPipeline
from transformers import GenerationConfig

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT, load_single
from tianyi.models.qwen_green_screen_inpainting import infer

from_model_config = GenerationConfig.from_model_config


def generation_config(model_config):
    # Transformers 4.51 expects a config object for Qwen's nested text dictionary.
    if isinstance(getattr(model_config, "text_config", None), dict):
        return GenerationConfig.from_dict(
            model_config.to_dict(), _from_model_config=True
        )
    return from_model_config(model_config)


if __name__ == "__main__":
    GenerationConfig.from_model_config = staticmethod(generation_config)
    load_pipeline = partial(
        load_single, base=EDIT, pipeline_class=QwenImageEditPipeline, cpu_threads=6
    )
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
