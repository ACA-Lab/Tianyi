"""Generate camera-conditioned video with DreamX-World-5B."""

import json
from pathlib import Path

from tianyi.models.video_diffusion import read_requests, write_rounded_video

SOURCE = Path("/opt/tianyi/dreamx-world")


def load_pipeline(recipe, device, latent_frames, *, swap_text=False):
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from pipeline.pipeline_causal_camera import CausalCameraInferencePipeline
    from safetensors.torch import load_file
    from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb

    from tianyi.models.modelscope_files import download_files

    checkpoint = hf_hub_download(**recipe["checkpoint"])
    wan = download_files(**recipe["wan"])
    configs = SOURCE / "configs/dreamx-ar"
    config = OmegaConf.merge(
        OmegaConf.load(configs / "default_config.yaml"),
        OmegaConf.load(configs / "causal_camera_forcing_5b.yaml"),
    )
    pipeline = CausalCameraInferencePipeline(
        config,
        device=device,
        num_output_frames=latent_frames,
        model_config_path=str(configs / "config.json"),
        text_encoder_path=str(wan / "models_t5_umt5-xxl-enc-bf16.pth"),
        tokenizer_path=str(wan / "google/umt5-xxl"),
        vae_path=str(wan / "Wan2.2_VAE.pth"),
    )
    weights = load_file(checkpoint)
    pipeline.generator.load_state_dict(
        {f"model.{key}": tensor for key, tensor in weights.items()}
    )
    del weights
    pipeline.to(dtype=torch.bfloat16)
    if swap_text or (device.type == "cuda" and get_cuda_free_memory_gb(device) < 40):
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    else:
        pipeline.text_encoder.to(device)
    pipeline.generator.to(device)
    pipeline.vae.to(device)
    return pipeline


def generate(pipeline, request, sampling, device, latent_frames, noise_factory=None):
    import torch
    from inference_ar_forcing import cam_params_to_prope_dict
    from PIL import Image
    from torchvision import transforms
    from utils.misc import set_seed
    from utils.postprocess import postprocess_video_frames
    from utils.trajectory_processor import Camera, generate_trajectory_from_json

    height, width = sampling["height"], sampling["width"]
    set_seed(request["seed"])
    transform = transforms.Compose(
        [
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    with Image.open(request["image"]) as image:
        pixels = transform(image.convert("RGB"))
    pixels = pixels.unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
    latent = pipeline.vae.encode_to_latent(pixels).to(
        device=device, dtype=torch.bfloat16
    )
    shape = (1, latent_frames, *latent.shape[2:])
    if noise_factory is None:
        noise = torch.randn(shape, device=device, dtype=torch.bfloat16)
    else:
        pipeline.noise_sequence = noise_factory(request["seed"])
        noise = pipeline.noise_sequence(
            torch.empty(shape, device=device, dtype=torch.bfloat16)
        )
    noise[:, 0] = latent
    _, camera_params, _ = generate_trajectory_from_json(
        trajectory_spec=sampling["trajectory"],
        num_frames=sampling["frames"],
        return_cam_params=True,
    )
    cameras = [Camera(row.tolist()) for row in camera_params]
    control = cam_params_to_prope_dict(cameras, device=device, chunk_relative=True)
    with torch.no_grad():
        video, _ = pipeline.inference(
            noise=noise,
            text_prompts=[request["prompt"]],
            y=None,
            y_camera=control,
            return_latents=True,
        )
    pixels = 255.0 * video.permute(0, 1, 3, 4, 2).cpu()
    pipeline.vae.model.clear_cache()
    pixels = postprocess_video_frames(
        pixels, reference_frame=pixels[0, 0], color_correction_strength=0.3
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    write_rounded_video(pixels[0].float().numpy() / 255.0, output, fps=sampling["fps"])


def main(*, device="cuda:0", noise_factory=None, swap_text=False):
    requests = read_requests(__doc__, image_conditioned=True)
    import torch

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = recipe["sampling"]
    device = torch.device(device)
    latent_frames = (sampling["frames"] - 1) // 4 + 1
    pipeline = load_pipeline(recipe, device, latent_frames, swap_text=swap_text)
    for request in requests:
        generate(pipeline, request, sampling, device, latent_frames, noise_factory)


if __name__ == "__main__":
    main()
