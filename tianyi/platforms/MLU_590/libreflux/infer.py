"""Generate images with LibreFLUX on MLU590."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/libreflux/config.json"
SCHEDULER = Path(
    "/opt/tianyi/dexined/deps/diffusers/schedulers/scheduling_flow_match_euler_discrete.py"
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def apply_rope(query, key, rotation):
    # LibreFLUX uses the 2 × 2 rotation matrices from Diffusers 0.30.3.
    def rotate(states):
        pairs = states.float().reshape(*states.shape[:-1], -1, 1, 2)
        output = rotation[..., 0] * pairs[..., 0] + rotation[..., 1] * pairs[..., 1]
        return output.reshape_as(states).to(states.dtype)

    return rotate(query), rotate(key)


def cache_rotations(embedding):
    forward = embedding.forward
    positions = table = None

    def lookup(ids):
        nonlocal positions, table
        # EmbedND builds its frequencies in FP64, which requires CPU on MLU590.
        cpu_ids = ids.detach().cpu()
        if (
            positions is None
            or table.device != ids.device
            or not torch.equal(positions, cpu_ids)
        ):
            positions = cpu_ids.clone()
            table = forward(cpu_ids).to(ids.device)
        return table

    embedding.forward = lookup


def load_pipeline(config):
    from diffusers.models import attention_processor

    source = Path(snapshot_download(**config["checkpoint"]))
    with patch.object(attention_processor, "apply_rope", apply_rope, create=True):
        transformer = load_module("transformer", source / "transformer/transformer.py")
        pipeline = load_module("libreflux_pipeline", source / "pipeline.py")

    # Keep the original scheduler alongside the 0.36 pipeline loader.
    scheduler = load_module("diffusers.schedulers.libreflux_flow_match", SCHEDULER)
    options = dict(
        torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    )
    model = transformer.FluxTransformer2DModelWithMasking.from_pretrained(
        source / "transformer", **options
    )
    pipe = pipeline.CustomPipeline.from_pretrained(
        source,
        transformer=model,
        scheduler=scheduler.FlowMatchEulerDiscreteScheduler.from_pretrained(
            source / "scheduler", local_files_only=True
        ),
        trust_remote_code=True,
        **options,
    )
    cache_rotations(model.pos_embed)
    # Keep offloaded weights in RAM so each transfer avoids rereading the checkpoint.
    with torch.no_grad():
        for component in (pipe.vae, pipe.text_encoder, pipe.text_encoder_2, model):
            for parameter in component.parameters():
                parameter.set_(parameter.clone())
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.libreflux.infer import generate

    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"device": torch.device("mlu:0")},
    )
