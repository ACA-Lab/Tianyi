"""Edit an RGB photograph with LightX2V's block-causal Qwen Image Edit pipeline."""

from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from qwen_edit_causal.pipeline_qwenimage_edit_plus_causal import (
    QwenImageEditPlusCausalPipeline,
)
from qwen_edit_causal.transformer_qwenimage_edit_causal import (
    QwenImageTransformerCausal2DModel,
)
from transformers import Qwen2Tokenizer

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511
from tianyi.models.qwen_image_edit_2511.infer import edit


def create_pipeline(config, pipeline_class):
    torch.set_num_threads(4)
    weights = {
        "pretrained_model_name_or_path": config["pretrained_model_name_or_path"],
        "revision": config["revision"],
        "torch_dtype": torch.bfloat16,
    }
    transformer = QwenImageTransformerCausal2DModel.from_pretrained(
        **weights, subfolder="transformer"
    )
    return pipeline_class.from_pretrained(
        **weights,
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"]),
        tokenizer=Qwen2Tokenizer.from_pretrained(**EDIT_2511, subfolder="tokenizer"),
    )


def load_pipeline(config):
    pipe = create_pipeline(config, QwenImageEditPlusCausalPipeline)
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
