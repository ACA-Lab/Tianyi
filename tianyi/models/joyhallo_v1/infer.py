"""Animate a portrait from Mandarin speech with JoyHallo-v1."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def load_network(checkpoint, unet_config, cfg, device):
    import torch
    from joyhallo.models.audio_proj import AudioProjModel
    from joyhallo.models.face_locator import FaceLocator
    from joyhallo.models.image_proj import ImageProjModel
    from joyhallo.models.unet_2d_condition import UNet2DConditionModel
    from joyhallo.models.unet_3d import UNet3DConditionModel
    from omegaconf import OmegaConf

    video_config = {
        **unet_config,
        "_class_name": "UNet3DConditionModel",
        "down_block_types": ["CrossAttnDownBlock3D"] * 3 + ["DownBlock3D"],
        "up_block_types": ["UpBlock3D"] + ["CrossAttnUpBlock3D"] * 3,
        "mid_block_type": "UNetMidBlock3DCrossAttn",
    }
    with torch.device("meta"):
        net = torch.nn.Module()
        net.reference_unet = UNet2DConditionModel.from_config(unet_config)
        net.denoising_unet = UNet3DConditionModel.from_config(
            video_config, **OmegaConf.to_container(cfg.unet_additional_kwargs)
        )
        net.face_locator = FaceLocator(conditioning_embedding_channels=320)
        net.imageproj = ImageProjModel(
            cross_attention_dim=768,
            clip_embeddings_dim=512,
            clip_extra_context_tokens=4,
        )
        net.audioproj = AudioProjModel(
            seq_len=5,
            blocks=12,
            channels=768,
            intermediate_dim=512,
            output_dim=768,
            context_tokens=32,
        )
    weights = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    net.load_state_dict(weights, assign=True)
    net.eval().to(device, dtype=torch.float16)
    if device == "cuda":
        net.reference_unet.enable_xformers_memory_efficient_attention()
        net.denoising_unet.enable_xformers_memory_efficient_attention()
    return net


def use_cpu_preprocessing(native):
    import torch
    from audio_separator.separator import Separator
    from joyhallo.datasets import image_processor

    face_analysis = image_processor.FaceAnalysis

    def cpu_face_analysis(*args, **kwargs):
        kwargs["providers"] = ["CPUExecutionProvider"]
        return face_analysis(*args, **kwargs)

    class CPUAudioProcessor(native.AudioProcessor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, device="cpu")

    def cpu_separator_device(separator):
        separator.torch_device_cpu = torch.device("cpu")
        separator.torch_device = separator.torch_device_cpu
        separator.onnx_execution_provider = ["CPUExecutionProvider"]

    image_processor.FaceAnalysis = cpu_face_analysis
    native.AudioProcessor = CPUAudioProcessor
    Separator.setup_torch_device = cpu_separator_device


def animate(image, audio, output, *, device="cuda", configure=None):
    import joyhallo_inference as native
    import torch
    from accelerate import Accelerator
    from diffusers import AutoencoderKL
    from huggingface_hub import hf_hub_download, snapshot_download
    from omegaconf import OmegaConf

    torch.set_num_threads(8)
    checkpoint = Path(
        snapshot_download(
            "jdh-algo/JoyHallo-v1",
            revision="098012a25cebbae69c9adcbf2931830c0be78024",
            allow_patterns=["config.json", "net.pth"],
        )
    )
    hallo = Path(
        snapshot_download(
            "fudan-generative-ai/hallo",
            revision="e808a77174645203e1cc97240539e033984b3972",
            allow_patterns=["face_analysis/models/*", "audio_separator/*"],
        )
    )
    cfg = OmegaConf.load(checkpoint / "config.json")
    cfg.wav2vec_config.model_path = snapshot_download(
        "TencentGameMate/chinese-wav2vec2-base",
        revision="3991242c806928916fff4a8c0e4f76acf661b743",
        allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"],
    )
    cfg.vae_model_path = snapshot_download(
        "stabilityai/sd-vae-ft-mse",
        revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    cfg.face_analysis_model_path = str(hallo / "face_analysis")
    cfg.audio_separator.model_path = str(hallo / "audio_separator/Kim_Vocal_2.onnx")
    cfg.ref_img_path, cfg.audio_path = [str(image)], [str(audio)]

    architecture = hf_hub_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "unet/config.json",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    )
    net = load_network(
        checkpoint / "net.pth", json.loads(Path(architecture).read_text()), cfg, device
    )
    vae = (
        AutoencoderKL.from_pretrained(
            cfg.vae_model_path,
            local_files_only=True,
            torch_dtype=torch.float16,
        )
        .to(device)
        .eval()
    )
    if configure is not None:
        configure(net)
    _, scheduler = native.get_noise_scheduler(cfg)
    use_cpu_preprocessing(native)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="joyhallo-") as directory:
        work = Path(directory)
        pretrained = work / "pretrained_models"
        pretrained.mkdir()
        (pretrained / "face_analysis").symlink_to(cfg.face_analysis_model_path)
        # Upstream MediaPipe resolves its landmark model relative to cwd.
        previous = Path.cwd()
        os.chdir(work)
        try:
            native.log_validation(
                accelerator=Accelerator(mixed_precision="no"),
                vae=vae,
                net=net,
                scheduler=scheduler,
                width=cfg.data.train_width,
                height=cfg.data.train_height,
                clip_length=cfg.data.n_sample_frames,
                cfg=cfg,
                save_dir=directory,
                face_analysis_model_path=cfg.face_analysis_model_path,
            )
        finally:
            os.chdir(previous)
        video = work / f"0_{image.name.split('.')[0]}_{audio.name.split('.')[0]}.mp4"
        shutil.move(video, output)


def main(*, device="cuda", configure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    animate(
        args.image.resolve(),
        args.audio.resolve(),
        args.output.resolve(),
        device=device,
        configure=configure,
    )


if __name__ == "__main__":
    main()
