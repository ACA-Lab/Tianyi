"""Generate speech-driven video with MoCha on one MLU590."""

import json
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKLHunyuanVideo,
    FlowMatchEulerDiscreteScheduler,
    HunyuanVideoPipeline,
)
from pipeline_hunyuan_video_mocha import HunyuanVideoMoChaPipeline
from transformer_hunyuan_video_mocha import HunyuanVideoTransformer3DModelMoCha

from tianyi.models.mocha_demo.infer import (
    NEGATIVE_PROMPT,
    download_base,
    download_checkpoint,
    load_embedder,
    write_video,
)
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"


class MoChaPipeline(HunyuanVideoMoChaPipeline):
    def get_prompt_embeddings(self, prompts, device=None, dtype=None):
        key = (prompts,) if isinstance(prompts, str) else tuple(prompts)
        embeds, pooled, mask = self.prepared_text[key]
        return (
            embeds.to(device=device, dtype=dtype),
            pooled.to(device=device, dtype=dtype),
            mask.to(device),
        )


def prepare_conditions(base, requests):
    encoder = HunyuanVideoPipeline.from_pretrained(
        base, transformer=None, vae=None, local_files_only=True
    )
    for model in (encoder.text_encoder, encoder.text_encoder_2):
        model.eval().to(device=DEVICE, dtype=torch.bfloat16)
    wav = load_embedder(DEVICE)
    result = []
    for request in requests:
        audio = wav.embed(audio_path=str(request["audio"]))
        count = (min(len(audio), 129) - 1) // 4 * 4 + 1
        prompt = request["prompt"]
        negative = tuple(t.cpu() for t in encoder.encode_prompt(prompt=NEGATIVE_PROMPT))
        positive = tuple(t.cpu() for t in encoder.encode_prompt(prompt=[prompt]))
        result.append(
            (audio[:count].cpu(), {(NEGATIVE_PROMPT,): negative, (prompt,): positive})
        )
    return result


def load_transformer(base):
    config = json.loads((Path(base) / "transformer/config.json").read_text())
    with init_empty_weights():
        model = HunyuanVideoTransformer3DModelMoCha(
            **{
                name: value
                for name, value in config.items()
                if not name.startswith("_")
            }
        )
    state = torch.load(
        download_checkpoint(), map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(
        {
            name.removeprefix("transformer."): tensor.to(torch.bfloat16)
            for name, tensor in state.items()
        },
        strict=True,
        assign=True,
    )
    return model.eval().to(DEVICE)


def denoise(base, requests, conditions):
    transformer = load_transformer(base)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        base, subfolder="scheduler", local_files_only=True
    )
    pipe = MoChaPipeline(
        transformer=transformer, vae=None, scheduler=scheduler, txt_encoder=None
    )
    latents = []
    for request, (audio, text) in zip(requests, conditions, strict=True):
        pipe.prepared_text = text
        frames = pipe(
            prompts=[request["prompt"]],
            negative_prompt=NEGATIVE_PROMPT,
            audio_embeds=[audio.to(DEVICE)],
            height=480,
            width=832,
            num_frames=len(audio),
            num_inference_steps=50,
            generator=torch.Generator(device=DEVICE).manual_seed(request["seed"]),
            guidance_scale=7.0,
            audio_guidance_scale=2.0,
            timestep_shift=7.0,
            task="st2v",
            output_type="latent",
        ).frames
        latents.append(frames.cpu())
    return latents, pipe.video_processor


@torch.no_grad()
def main():
    requests = read_requests(__doc__, audio_conditioned=True)
    set_precision()
    base = download_base()
    conditions = prepare_conditions(base, requests)
    torch.mlu.empty_cache()
    latents, processor = denoise(base, requests, conditions)
    torch.mlu.empty_cache()
    vae = (
        AutoencoderKLHunyuanVideo.from_pretrained(
            base, subfolder="vae", low_cpu_mem_usage=False, local_files_only=True
        )
        .eval()
        .to(device=DEVICE, dtype=torch.bfloat16)
    )
    vae.enable_tiling()
    for request, latent in zip(requests, latents, strict=True):
        decoded = vae.decode(
            latent.to(device=DEVICE, dtype=vae.dtype) / vae.config.scaling_factor,
            return_dict=False,
        )[0]
        frames = processor.postprocess_video(decoded, output_type="np")[0]
        write_video(
            np.clip(frames * 255, 0, 255).astype(np.uint8),
            request["audio"],
            request["output"],
        )


if __name__ == "__main__":
    main()
