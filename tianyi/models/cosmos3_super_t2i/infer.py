"""Generate images with Cosmos3 Super on a single A100."""

from pathlib import Path

import torch
from accelerate import cpu_offload
from diffusers import Cosmos3OmniPipeline, UniPCMultistepScheduler
from diffusers.hooks import apply_group_offloading
from huggingface_hub import snapshot_download

from tianyi.models.cosmos_predict2_guardrail import load_guardrail
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")
DEVICE = torch.device("cuda:0")


def load_pipeline(config):
    weights = snapshot_download(**config["checkpoint"])
    torch.cuda.set_per_process_memory_fraction(0.9, DEVICE)
    pipeline = Cosmos3OmniPipeline.from_pretrained(
        weights,
        safety_checker=load_guardrail(),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    apply_group_offloading(
        pipeline.transformer,
        onload_device=DEVICE,
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        use_stream=True,
        record_stream=True,
    )
    cpu_offload(pipeline.vae, execution_device=DEVICE)
    # Native group offload stores the transformer parameters on CPU.
    pipeline._get_execution_device = lambda: DEVICE
    pipeline.scheduler = UniPCMultistepScheduler.from_config(
        pipeline.scheduler.config, flow_shift=3.0
    )
    return pipeline


@torch.inference_mode()
def generate(pipeline, prompt, *, seed, **sampling):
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
