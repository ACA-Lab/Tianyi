"""Load the shared Kairos runtime and generate text-to-video requests."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

ROOT = Path("/opt/tianyi/kairos")


@torch.no_grad()
def restore_awq_floats(encoder, source):
    tensors = encoder.state_dict()
    mapping = encoder._checkpoint_conversion_mapping
    for shard in Path(source).glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as checkpoint:
            for key in checkpoint.keys():
                if key == "lm_head.weight":
                    continue
                name = key
                for pattern, replacement in mapping.items():
                    name = re.sub(pattern, replacement, name)
                target = tensors[name]
                if not target.is_floating_point():
                    continue
                value = checkpoint.get_tensor(key)
                expected = value.to(target.dtype)
                loaded = target.cpu()
                if torch.equal(expected, loaded):
                    continue
                if not torch.equal(value.to(torch.float16).to(target.dtype), loaded):
                    raise ValueError(f"Unexpected AWQ tensor values for {key}")
                # AutoAWQ stages floating weights in FP16 before Kairos casts them.
                target.copy_(expected)


def load_model(settings, *, recover_awq, autoawq=True):
    from kairos.apis.builder import build_model_pipeline
    from kairos.modules.utils import parallel_state
    from mmengine import Config

    config = Config.fromfile(
        str(ROOT / "kairos/configs" / settings["architecture"])
    ).pipeline
    parallel_state.reset_cfg()

    if autoawq:
        # Load AutoAWQ after Kairos installs the Transformers activation alias.
        from awq.modules.linear import gemm

        # The recorded CUDA 12.4 route dequantizes before torch.matmul.
        gemm.TRITON_AVAILABLE = False
    config.pretrained_dit = hf_hub_download(
        settings["repository"],
        filename=settings["checkpoint"],
        revision=settings["revision"],
    )
    config.pipeline_args.vae_path = hf_hub_download(
        "Wan-AI/Wan2.1-T2V-14B",
        filename="Wan2.1_VAE.pth",
        revision=settings["vae_revision"],
    )
    awq = snapshot_download(
        "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
        revision=settings["awq_revision"],
        allow_patterns=["*.json", "*.safetensors", "merges.txt"],
    )
    config.pipeline_args.text_encoder_path = awq
    model = build_model_pipeline(config)
    encoder = model.pipe.prompter.text_encoder
    if recover_awq:
        restore_awq_floats(encoder, awq)
    # The text encoder consumes the final hidden states and discards logits.
    encoder.lm_head = torch.nn.Identity()
    return model


def save_video(model, preset, prompt, seed, output, *, warmup):
    from kairos.modules.utils import save_video as write_video

    request = {**preset, "prompt": prompt, "seed": seed}
    if warmup:
        model(**request)
    frames = model(**request)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_video(frames, str(output), fps=16, quality=5)


def run(
    config,
    description,
    *,
    recover_awq=False,
    warmup,
    distributed_backend="nccl",
    device="cuda",
):
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prompt is not None and args.output is None:
        parser.error("--prompt requires --output")

    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]
    )
    example = json.loads((ROOT / "examples/example_t2v_480P.json").read_text())
    preset = {
        key: example[key]
        for key in (
            "negative_prompt",
            "width",
            "height",
            "num_frames",
            "cfg_scale",
            "tiled",
        )
    }
    torch.get_device_module(device).set_device(0)
    with TemporaryDirectory() as work:
        rendezvous = (Path(work) / distributed_backend).as_uri()
        dist.init_process_group(
            distributed_backend, init_method=rendezvous, rank=0, world_size=1
        )
        try:
            model = load_model(
                json.loads(config.read_text()),
                recover_awq=recover_awq,
                autoawq=device == "cuda",
            )
            for request in requests:
                save_video(
                    model,
                    preset,
                    request["prompt"],
                    request["seed"],
                    Path(request["output"]),
                    warmup=warmup,
                )
        finally:
            dist.destroy_process_group()
