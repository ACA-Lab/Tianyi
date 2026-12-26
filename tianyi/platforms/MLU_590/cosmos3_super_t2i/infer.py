"""Generate a single image with Cosmos3 Super on MLU590."""

import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import initial_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).with_name("config.json")
DEVICE = torch.device("mlu:0")


def cache_block(group):
    # Keep the first upload alive after Diffusers restores the CPU parameters.
    pinned = group._pinned_memory_tensors
    offload = group._offload_to_memory
    cached = {}

    @contextmanager
    def sources():
        if cached:
            yield cached
        else:
            with pinned() as tensors, torch.inference_mode(False), torch.no_grad():
                yield tensors

    def restore():
        if not cached:
            with torch.inference_mode(False), torch.no_grad():
                for parameter in group.cpu_param_dict:
                    cached[parameter] = parameter.detach()
        offload()

    group._pinned_memory_tensors = sources
    group._offload_to_memory = restore


def load_pipeline(config):
    sys.modules.update(transformer_engine=None, xformers=None)
    from accelerate import cpu_offload
    from diffusers import Cosmos3OmniPipeline, UniPCMultistepScheduler
    from diffusers.hooks import group_offloading

    from tianyi.models.cosmos_predict2_guardrail import load_guardrail

    set_precision()
    torch.mlu.set_per_process_memory_fraction(0.9, 0)
    weights = snapshot_download(**config["checkpoint"])
    pipeline = Cosmos3OmniPipeline.from_pretrained(
        weights,
        safety_checker=load_guardrail(),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    group_offloading.apply_group_offloading(
        pipeline.transformer,
        onload_device=DEVICE,
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        use_stream=True,
        record_stream=True,
    )
    # The first 28 BF16 blocks occupy 50.9 GiB. Stream the remaining blocks.
    for layer in pipeline.transformer.layers[:28]:
        hook = layer._diffusers_hook.get_hook(group_offloading._GROUP_OFFLOADING)
        cache_block(hook.group)
    cpu_offload(pipeline.vae, execution_device=DEVICE)
    pipeline._get_execution_device = lambda: DEVICE
    pipeline.scheduler = UniPCMultistepScheduler.from_config(
        pipeline.scheduler.config, flow_shift=3.0
    )
    return pipeline


@torch.inference_mode()
def generate(pipeline, prompt, *, seed, **sampling):
    from diffusers.models.transformers import transformer_cosmos3
    from diffusers.pipelines.cosmos import pipeline_cosmos3_omni

    from .attention import attention

    draw = partial(initial_noise, positive_zero=True)
    with (
        patch.object(pipeline_cosmos3_omni, "randn_tensor", draw),
        patch.object(transformer_cosmos3, "dispatch_attention_fn", attention),
    ):
        return pipeline(
            prompt,
            num_frames=1,
            generator=torch.Generator(device=DEVICE).manual_seed(seed),
            **sampling,
        ).video[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, generate=generate, allow_negative_prompt=True
    )
