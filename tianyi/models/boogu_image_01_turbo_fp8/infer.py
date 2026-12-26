"""Generate with the original Boogu Turbo FP8 weights on an A100."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel
from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline
from boogu.schedulers.scheduling_flow_match_euler_discrete_time_shifting import (
    FlowMatchEulerDiscreteScheduler,
)
from diffusers import AutoencoderKL
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torchao.quantization import Float8Tensor
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
from transformers import (
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)

from tianyi.models.text_to_image import run_cli


def load_transformer(directory):
    # The original TorchAO wrapper carries the quantized values and their scales.
    with torch.serialization.safe_globals([Float8Tensor, KernelPreference]):
        model = BooguImageTransformer2DModel.from_pretrained(
            directory,
            torch_dtype=torch.bfloat16,
            use_safetensors=False,
            local_files_only=True,
        )
        weights = {}
        for file in sorted(directory.glob("*.bin")):
            tensors = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            for name, tensor in tensors.items():
                if isinstance(tensor, Float8Tensor):
                    weights[name] = tensor.dequantize(torch.bfloat16)
                else:
                    weights[name] = tensor.to(torch.bfloat16)
    model.load_state_dict(weights, strict=True, assign=True)
    return model


def load_mllm(directory):
    config = Qwen3VLConfig.from_pretrained(directory, local_files_only=True)
    block_rows, block_cols = config.quantization_config["weight_block_size"]
    del config.quantization_config
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = Qwen3VLForConditionalGeneration(config)
    finally:
        torch.set_default_dtype(previous)

    files = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = {}
    with ExitStack() as stack:
        shards = {
            filename: stack.enter_context(
                safe_open(directory / filename, framework="pt", device="cpu")
            )
            for filename in set(files.values())
        }
        for name in model.state_dict():
            tensor = shards[files[name]].get_tensor(name)
            scale_key = name + "_scale_inv"
            if scale_key in files:
                scale = shards[files[scale_key]].get_tensor(scale_key)
                expanded = scale.repeat_interleave(block_rows, 0).repeat_interleave(
                    block_cols, 1
                )
                tensor = (
                    tensor.float() * expanded[: tensor.shape[0], : tensor.shape[1]]
                ).to(torch.bfloat16)
            weights[name] = tensor
    model.load_state_dict(weights, strict=True, assign=True)
    return model


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(8)
    root = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    pipe = BooguImageTurboPipeline(
        transformer=load_transformer(root / "transformer"),
        mllm=load_mllm(root / "mllm"),
        vae=AutoencoderKL.from_pretrained(
            root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
        ),
        processor=Qwen3VLProcessor.from_pretrained(
            root / "processor", local_files_only=True
        ),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            root / "scheduler", local_files_only=True
        ),
    )
    pipe.enable_model_cpu_offload_flag = True
    pipe.enable_model_cpu_offload(device=device)

    def generate(prompt, *, generator, **sampling):
        return pipe(
            instruction=[prompt], generator=generator, device=device, **sampling
        )

    return generate


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
