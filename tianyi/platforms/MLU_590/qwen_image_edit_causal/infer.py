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
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sd_fp16 import separate_linear_bias


def load_pipeline(config):
    set_precision()
    torch.set_num_threads(4)
    weights = {
        "pretrained_model_name_or_path": config["pretrained_model_name_or_path"],
        "revision": config["revision"],
        "torch_dtype": torch.bfloat16,
    }
    transformer = QwenImageTransformerCausal2DModel.from_pretrained(
        **weights, subfolder="transformer"
    )
    pipe = QwenImageEditPlusCausalPipeline.from_pretrained(
        **weights,
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"]),
        tokenizer=Qwen2Tokenizer.from_pretrained(**EDIT_2511, subfolder="tokenizer"),
    )
    separate_linear_bias(pipe.transformer)
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models" / "qwen_image_edit_causal"
    run_cli(load_pipeline, edit, model / "config.json", __doc__)
