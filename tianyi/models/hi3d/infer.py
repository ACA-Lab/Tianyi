"""Generate a 16-frame Hi3D orbit from an image.

Sampling follows Hi3D-Official, copyright (c) 2024 yanghb22-fdu (MIT).
"""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import rembg
import torch
from dataset.opencv_transforms.functional import center_crop, to_tensor
from einops import rearrange
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from PIL import Image
from pytorch_lightning import seed_everything
from sgm.util import append_dims, instantiate_from_config
from vtdm.util import export_to_video, tensor2vid

SOURCE = Path("/opt/tianyi/hi3d")
FRAME_COUNT = 16
FPS = 8
SUPPORT_WEIGHTS = (
    "ckpts/open_clip_pytorch_model.bin",
    "ckpts/ViT-L-14.pt",
    "ckpts/dpt_hybrid_384.pt",
    "ckpts/metric_models/sac+logos+ava1-l14-linearMSE.pth",
)


def checkpoint_files():
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    assets = Path(hf_hub_download(**checkpoint, filename="ckpts.zip"))
    destination = Path(torch.hub.get_dir()) / "hi3d" / checkpoint["revision"]
    with ZipFile(assets) as archive:
        for name in SUPPORT_WEIGHTS:
            file = destination / name
            if file.is_file():
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            # Publish each member after extraction completes, so concurrent runs can share it.
            with TemporaryDirectory(dir=file.parent) as directory:
                temporary = Path(directory) / file.name
                with archive.open(name) as src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                temporary.replace(file)
    stages = [
        hf_hub_download(**checkpoint, filename=f"{name}_stage.pt")
        for name in ("first", "second")
    ]
    return destination / "ckpts", stages


def load_stage(config_name, weights, assets, device):
    config = OmegaConf.load(SOURCE / "configs" / config_name)
    for encoder in config.model.params.conditioner_config.params.emb_models:
        target = encoder.target
        if target.endswith(".FrozenOpenCLIPImagePredictionEmbedder"):
            embedding = encoder.params.open_clip_embedding_config.params
            embedding.version = str(assets / "open_clip_pytorch_model.bin")
        elif target.endswith(".AesEmbedder"):
            encoder.params = {"weights_dir": str(assets)}
        elif target.endswith(".DepthEmbedder"):
            encoder.params.weights_dir = str(assets)
    model = instantiate_from_config(config.model).cpu()
    model.init_from_ckpt(weights)
    return model.to(device).half()


def save_white_image(image_path, output, session):
    with Image.open(image_path) as image:
        rgba = rembg.remove(image, session=session).convert("RGBA")
    white = Image.new("RGB", rgba.size, "white")
    white.paste(rgba, mask=rgba.getchannel("A"))
    white.save(output)


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            valid, frame = cap.read()
            if not valid:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} frames in {path}, got {len(frames)}")
    return frames


def video_tensor(frames, device):
    images = [to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
    return torch.stack([(image - 0.5) * 2.0 for image in images], dim=1).to(device)


def denoiser_args(model, frames, **condition):
    batch = model.add_custom_cond({"video": frames[None], **condition}, infer=True)
    with torch.autocast(model.device.type, dtype=torch.float16):
        conditional, unconditional = model.conditioner.get_unconditional_conditioning(
            batch,
            force_uc_zero_embeddings=["cond_frames", "cond_frames_without_noise"],
        )

    def denoise(latent, sigma, conditioning):
        return model.denoiser(
            model.model,
            latent,
            sigma,
            conditioning,
            image_only_indicator=indicator,
            num_video_frames=batch["num_video_frames"],
        )

    indicator = torch.zeros(2, model.num_samples, device=model.device)
    return denoise, conditional, unconditional


def decode_video(model, latents):
    samples = model.decode_first_stage(latents.half())
    return tensor2vid(
        rearrange(samples, "(b t) c h w -> b c t h w", t=model.num_samples)
    )


@torch.no_grad()
def coarse_video(model, white_path, elevation, output, randn):
    image = cv2.imread(str(white_path))
    height, width = image.shape[:2]
    size = 512
    scale = max(size / height, size / width)
    resized = cv2.resize(image, (math.ceil(width * scale), math.ceil(height * scale)))
    cropped = center_crop(resized, [size, size])
    frames = video_tensor([cropped] * FRAME_COUNT, model.device)
    model.num_samples = FRAME_COUNT
    model.image_size = [size, size]
    denoise, cond, uncond = denoiser_args(
        model,
        frames,
        elevation=torch.tensor([elevation], device=model.device, dtype=torch.int64),
        fps_id=torch.tensor([7], device=model.device),
        motion_bucket_id=torch.tensor([127], device=model.device),
    )
    with torch.autocast(model.device.type, dtype=torch.float16):
        noise = randn((FRAME_COUNT, 4, size // 8, size // 8), device=model.device)
        samples = model.sampler(denoise, noise, cond=cond, uc=uncond)
    export_to_video(decode_video(model, samples), str(output), use_cv2=False, fps=FPS)


@torch.no_grad()
def refine_video(model, white_path, first_video, elevation, output, randn):
    size = 1024
    model.num_samples = FRAME_COUNT
    model.image_size = [size, size]
    inputs = read_video(first_video)
    inputs[0] = cv2.imread(str(white_path))
    frames = video_tensor(
        [cv2.resize(frame, (size, size)) for frame in inputs], model.device
    )

    sampler = model.sampler
    sigmas = sampler.discretization(sampler.num_steps, device=sampler.device)
    scale_input = frames.new_ones([FRAME_COUNT])
    noise = randn((FRAME_COUNT, 4, size // 8, size // 8), device=model.device)
    latents = noise.clone()
    references = [
        model.encode_first_stage(frame[None].half()) for frame in frames.unbind(dim=1)
    ]
    latents *= torch.sqrt(1.0 + sigmas[0] ** 2.0)
    denoise, cond, uncond = denoiser_args(
        model,
        frames,
        elevation=torch.tensor([elevation], device=model.device, dtype=torch.int64),
    )
    for index in sampler.get_sigma_gen(len(sigmas)):
        alpha = math.pow(0.5 * (1 + math.cos(index / sampler.num_steps)), 40.0)
        for frame_index, reference in enumerate(references):
            row = slice(frame_index, frame_index + 1)
            target = noise[row] * append_dims(sigmas[index], reference.ndim) + reference
            latents[row] = latents[row] * (1 - alpha) + target * alpha
        with torch.autocast(model.device.type, dtype=torch.float16):
            latents = sampler.step_call(
                denoise, latents, index, scale_input, sigmas, len(sigmas), cond, uncond
            )
    export_to_video(decode_video(model, latents), str(output), use_cv2=False, fps=FPS)


def generate(requests, *, device="cuda", noise_factory=None):
    assets, (first_weights, second_weights) = checkpoint_files()
    seed_everything(0)
    model = load_stage("inference-v01.yaml", first_weights, assets, device)
    for image, directory, elevation, seed in requests:
        directory.mkdir(parents=True, exist_ok=True)
        seed_everything(seed)
        randn = noise_factory(model, seed) if noise_factory else torch.randn
        session = rembg.new_session("u2net", providers=["CPUExecutionProvider"])
        white = directory / "white.png"
        save_white_image(image, white, session)
        coarse_video(model, white, elevation, directory / "first.mp4", randn)
    del model
    torch.get_device_module(device).empty_cache()

    seed_everything(0)
    model = load_stage("inference-v02.yaml", second_weights, assets, device)
    for _, directory, elevation, seed in requests:
        seed_everything(seed)
        randn = noise_factory(model, seed) if noise_factory else torch.randn
        refine_video(
            model,
            directory / "white.png",
            directory / "first.mp4",
            elevation,
            directory / "second.mp4",
            randn,
        )


def main(*, device="cuda", noise_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--elevation", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(
        [(args.image, args.output_dir, args.elevation, args.seed)],
        device=device,
        noise_factory=noise_factory,
    )


if __name__ == "__main__":
    main()
