"""Generate a HuMo video from a prompt, an image and audio."""

import argparse
import json
import os
from pathlib import Path

import torch
from common.config import create_object, load_config
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import parse_video_requests, write_rounded_video

MODEL = Path(__file__).resolve().parent
SOURCE = Path("/opt/tianyi/humo")
DEMO_AUDIO = SOURCE / "examples/audio1.wav"


def pipeline_config(config):
    weights = Path(snapshot_download(**config["checkpoint"])).resolve()
    wan = Path(snapshot_download(**config["wan_components"])).resolve()
    audio = Path(snapshot_download(**config["whisper"])).resolve()
    generation = config["generation"]
    os.chdir(SOURCE)
    return load_config(
        "humo/configs/inference/generate_1_7B.yaml",
        [
            "generation.mode=TIA",
            *(f"generation.{key}={value}" for key, value in generation.items()),
            f"diffusion.timesteps.sampling.steps={config['steps']}",
            f"dit.checkpoint_dir={weights / 'HuMo-1.7B/ema.pth'}",
            f"dit.zero_vae_path={weights / 'zero_vae_129frame.pt'}",
            f"vae.checkpoint={wan / 'Wan2.1_VAE.pth'}",
            f"text.t5_checkpoint={wan / 'models_t5_umt5-xxl-enc-bf16.pth'}",
            f"text.t5_tokenizer={wan / 'google/umt5-xxl'}",
            f"audio.wav2vec_model={audio}",
        ],
    )


def load_pipeline(cfg):
    pipeline = create_object(cfg)
    pipeline.configure_models()
    return pipeline


def main(*, load=load_pipeline, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=DEMO_AUDIO)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    for request in requests:
        request["image"] = Path(request["image"]).resolve()
        request["audio"] = Path(request.get("audio", args.audio)).resolve()
        request["output"] = Path(request["output"]).resolve()

    config = json.loads((MODEL / "config.json").read_text())
    cfg = pipeline_config(config)
    pipeline = load(cfg)
    generation = config["generation"]
    for request in requests:
        video = pipeline.inference(
            request["prompt"],
            str(request["image"]),
            str(request["audio"]),
            size=(generation["width"], generation["height"]),
            frame_num=generation["frames"],
            shift=config["shift"],
            sample_solver=config["solver"],
            sampling_steps=config["steps"],
            n_prompt=cfg.generation.sample_neg_prompt,
            seed=request["seed"],
            offload_model=False,
            device=torch.device(device),
        )
        frames = ((video.float() + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0)
        output = request["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        write_rounded_video(frames.cpu().numpy(), output, generation["fps"])


if __name__ == "__main__":
    main()
