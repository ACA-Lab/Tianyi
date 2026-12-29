"""Transfer the author-provided rotate action to a source image."""

import json
from pathlib import Path

import torch
from diffusers import CogVideoXDPMScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from models.autoencoder_kl_cogvideox import AutoencoderKLCogVideoX
from models.FlexiAct_processor import RefNetLoRAProcessor
from models.my_CogVideoI2V import CogVideoXTransformer3DModelIP
from models.my_pipeline_i2v import CogVideoXImageToVideoPipeline

from scripts.utils import compute_prompt_embeddings, get_gt_img
from tianyi.models.video_diffusion import read_requests

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16


def load_pipeline(config, *, device=DEVICE):
    base = snapshot_download(**config["base"])
    adapter_dir = Path(snapshot_download(**config["adapters"]))
    scheduler = CogVideoXDPMScheduler.from_pretrained(
        base, subfolder="scheduler", local_files_only=True
    )
    transformer = CogVideoXTransformer3DModelIP.from_pretrained(
        base, subfolder="transformer", torch_dtype=DTYPE, local_files_only=True
    ).to(device)
    transformer.set_attn_processor(
        {
            name: RefNetLoRAProcessor(dim=3072, stage=0, **config["refadapter"])
            for name in transformer.attn_processors
        }
    )
    for name in config["adapters"]["allow_patterns"]:
        weights = torch.load(adapter_dir / name, map_location="cpu", weights_only=True)
        _, unexpected = transformer.load_state_dict(weights, strict=False)
        if unexpected:
            raise ValueError(f"{name} has unknown parameters: {unexpected}")

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        base,
        transformer=transformer,
        scheduler=scheduler,
        torch_dtype=DTYPE,
        local_files_only=True,
    )
    # Rebind the custom subclass before moving the Diffusers pipeline to the device.
    pipe.transformer = transformer
    pipe.to(device=device, dtype=DTYPE)
    vae = AutoencoderKLCogVideoX.from_pretrained(
        base, subfolder="vae", local_files_only=True
    ).to(device=device, dtype=DTYPE)
    vae.enable_slicing()
    vae.enable_tiling()
    pipe.vae = vae
    return pipe


@torch.inference_mode()
def generate(
    pipe, request, sampling, *, device=DEVICE, randn=torch.randn, generator=None
):
    seed = request["seed"]
    torch.manual_seed(seed)
    getattr(torch, device.type).manual_seed_all(seed)
    height, width = sampling["height"], sampling["width"]
    image = get_gt_img(str(request["image"]), height, width)

    pipe.text_encoder.to(device)
    embeds = compute_prompt_embeddings(
        pipe.tokenizer,
        pipe.text_encoder,
        ["", request["prompt"]],
        226,
        device,
        DTYPE,
        requires_grad=False,
    )
    pipe.text_encoder.to("cpu")
    # The author moves the pipeline back to the device after encoding the prompt.
    pipe.to(device=device, dtype=DTYPE)

    frames = (sampling["num_frames"] - 1) // 4 + 1
    shape = (1, frames, 16, height // 8, width // 8)
    noise = randn(shape, device=device)
    image = image.permute(0, 2, 1, 3, 4).to(device=device, dtype=DTYPE)
    image_latent = pipe.vae.encode(image).latent_dist.sample()
    image_latent = image_latent.permute(0, 2, 1, 3, 4) * pipe.vae.config.scaling_factor
    padding = torch.zeros((1, frames - 1, *shape[2:]), device=device, dtype=DTYPE)
    if generator is None:
        generator = torch.Generator(device=device).manual_seed(seed)
    video = pipe(
        image=torch.cat((image_latent, padding), dim=1),
        latents=noise.to(DTYPE),
        prompt_embeds=embeds.to(DTYPE),
        generator=generator,
        output_type="pt",
        **sampling,
    ).frames[0]
    images = VaeImageProcessor.numpy_to_pil(VaeImageProcessor.pt_to_numpy(video))
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    return images, output


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = load_pipeline(config)
    for request in requests:
        frames, output = generate(pipe, request, config["sampling"])
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
