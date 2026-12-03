"""Translate video frames with Live2Diff's depth-conditioned streaming pipeline."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import live2diff_runner
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from PIL import Image


def extract_frames(video, folder):
    reader = cv2.VideoCapture(str(video))
    try:
        for index in range(66):
            ok, bgr = reader.read()
            if not ok:
                break
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                folder / f"{index:04d}.png"
            )
    finally:
        reader.release()


def model_config():
    path = Path(live2diff_runner.__file__).parent / "configs/base_config.yaml"
    config = OmegaConf.load(path)
    config.pretrained_model_path = snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        allow_patterns=[
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "tokenizer/*",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ],
    )
    config.motion_module_path = hf_hub_download(
        "Leoxing/Live2Diff",
        "live2diff.ckpt",
        revision="0e6801b3e805e37a6e27f99aa9e8ee6574d748c6",
    )
    config.depth_model_path = hf_hub_download(
        "lllyasviel/Annotators",
        "dpt_hybrid-midas-501f0c75.pt",
        revision="982e7edaec38759d914a963c48c4726685de7d96",
    )
    config.lcm_lora_path = snapshot_download(
        "latent-consistency/lcm-lora-sdv1-5",
        revision="cf2fced511dbe7e26c8d1d397e728fbab875db4b",
        allow_patterns=["pytorch_lora_weights.safetensors"],
    )
    config.third_party_dict = {"dreambooth": None, "clip_skip": 1}
    config.num_inference_steps = 50
    config.t_index_list = [25, 31, 37, 43]
    return config


def translate(video, prompt, output, seed):
    config = model_config()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    with TemporaryDirectory(dir=output.parent) as workdir:
        work = Path(workdir)
        folder = work / "frames"
        folder.mkdir()
        extract_frames(video, folder)
        config_path = work / "inference.yaml"
        OmegaConf.save(config, config_path)
        live2diff_runner.main(
            input=str(folder),
            config_path=str(config_path),
            prompt=prompt,
            output=str(output),
            height=512,
            width=512,
            max_frames=64,
            num_inference_steps=50,
            t_index_list=[25, 31, 37, 43],
            acceleration="xformers",
            enable_tiny_vae=False,
            fps=16,
            seed=seed,
            save_input=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    translate(args.video, args.prompt, args.output, args.seed)


if __name__ == "__main__":
    main()
