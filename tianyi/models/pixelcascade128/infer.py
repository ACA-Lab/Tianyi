"""Generate images with the PixelCascade128 Stage C LoRA and Stable Cascade decoder."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import StableCascadeDecoderPipeline, StableCascadePriorPipeline
from diffusers.loaders.single_file_utils import (
    convert_stable_cascade_unet_single_file_to_diffusers,
)
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.modelscope_files import download_files
from tianyi.models.pixelcascade128.lora import merge_lora


def load_prior(prior_dir, stage_c, lora_path, *, adapt_prior=None):
    pipe = StableCascadePriorPipeline.from_pretrained(
        prior_dir, variant="bf16", torch_dtype=torch.bfloat16, local_files_only=True
    )
    stage = load_file(stage_c)
    clip = load_file(prior_dir / "text_encoder/model.bf16.safetensors")
    merge_lora(stage, clip, lora_path)
    converted = convert_stable_cascade_unet_single_file_to_diffusers(stage)
    pipe.prior.load_state_dict(converted)
    pipe.text_encoder.load_state_dict(clip)
    if adapt_prior is not None:
        adapt_prior(pipe.prior)
    pipe.enable_model_cpu_offload()
    return pipe


def generator(request):
    return torch.Generator("cpu").manual_seed(request["seed"])


@torch.inference_mode()
def render(requests, config, *, adapt_prior=None):
    torch.set_num_threads(4)
    prior_dir = download_files(**config["prior"])
    decoder_dir = download_files(**config["decoder"])
    adapter = hf_hub_download(**config["lora"])
    prior = load_prior(
        prior_dir,
        decoder_dir / "stage_c_bf16.safetensors",
        adapter,
        adapt_prior=adapt_prior,
    )
    negative = config["negative_prompt"]
    embeddings = []
    for request in requests:
        result = prior(
            prompt=request["prompt"],
            negative_prompt=negative,
            generator=generator(request),
            **config["prior_sampling"],
        ).image_embeddings
        embeddings.append(result.to(device="cpu", dtype=torch.bfloat16))
        del result
    prior.maybe_free_model_hooks()
    del prior
    torch.cuda.empty_cache()

    decoder = StableCascadeDecoderPipeline.from_pretrained(
        decoder_dir, variant="bf16", torch_dtype=torch.bfloat16, local_files_only=True
    )
    decoder.enable_model_cpu_offload()
    for request, embedding in zip(requests, embeddings, strict=True):
        image = decoder(
            prompt=request["prompt"],
            image_embeddings=embedding.to("cuda"),
            negative_prompt=negative,
            generator=generator(request),
            output_type="pil",
            **config["decoder_sampling"],
        ).images[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


def main(*, adapt_prior=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests is None:
        if args.output is None:
            parser.error("--prompt requires --output")
        requests = [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]
    else:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    render(requests, config, adapt_prior=adapt_prior)


if __name__ == "__main__":
    main()
