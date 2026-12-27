"""Animate a human or animal portrait with speech audio."""

import argparse
import json
import shutil
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from src.config.argument_config import ArgumentConfig
from src.config.crop_config import CropConfig
from src.config.inference_config import InferenceConfig
from torch.hub import download_url_to_file, get_dir

from tianyi.models.video_diffusion import parse_video_requests


def author_audio(source):
    cache = Path(get_dir()) / "joyvasa"
    cache.mkdir(parents=True, exist_ok=True)
    audio = cache / f"{source['sha256']}.wav"
    if not audio.is_file():
        download_url_to_file(source["url"], str(audio), hash_prefix=source["sha256"])
    return audio


def load_assets(config):
    motion = Path(snapshot_download(**config["motion"]))
    renderer = Path(snapshot_download(**config["renderer"]))
    hubert = Path(snapshot_download(**config["audio_encoder"]))

    # The author HuBERT constructor resolves this path inside the container.
    weight_dir = Path(InferenceConfig.models_config).parents[2] / "pretrained_weights"
    weight_dir.mkdir(exist_ok=True)
    (weight_dir / "TencentGameMate:chinese-hubert-base").symlink_to(hubert)
    return motion, renderer, weight_dir


def load_pipeline(mode, assets, sampling):
    motion, renderer, author_weights = assets
    defaults = vars(ArgumentConfig(animation_mode=mode, **sampling))
    inference = InferenceConfig(
        **{
            field.name: defaults[field.name]
            for field in fields(InferenceConfig)
            if field.name in defaults
        },
        checkpoint_MotionGenerator=str(
            motion / "motion_generator/motion_generator_hubert_chinese.pt"
        ),
        motion_template_path=str(motion / "motion_template/motion_template.pkl"),
    )
    for component in ("F", "M", "G", "W", "S"):
        for suffix in ("", "_animal"):
            field = f"checkpoint_{component}{suffix}"
            relative = Path(getattr(inference, field)).relative_to(author_weights)
            setattr(inference, field, str(renderer / relative))
    crop = CropConfig(
        **{
            field.name: defaults[field.name]
            for field in fields(CropConfig)
            if field.name in defaults
        },
        insightface_root=str(renderer / "insightface"),
        landmark_ckpt_path=str(renderer / "liveportrait/landmark.onnx"),
        xpose_ckpt_path=str(renderer / "liveportrait_animals/xpose.pth"),
    )
    if mode == "animal":
        from src.live_portrait_wmg_pipeline_animal import LivePortraitPipelineAnimal

        return LivePortraitPipelineAnimal(inference_cfg=inference, crop_cfg=crop)
    from src.live_portrait_wmg_pipeline import LivePortraitPipeline

    return LivePortraitPipeline(inference_cfg=inference, crop_cfg=crop)


def generate(pipe, mode, request, audio, sampling):
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        args = ArgumentConfig(
            reference=str(request["image"]),
            audio=str(audio),
            animation_mode=mode,
            output_dir=directory,
            **sampling,
        )
        shutil.copyfile(pipe.execute(args), output)


def main(*, seed_device=torch.cuda.manual_seed_all, prepare_motion=None):
    parser = argparse.ArgumentParser(description=__doc__)
    audio_group = parser.add_mutually_exclusive_group(required=True)
    audio_group.add_argument("--audio", type=Path)
    audio_group.add_argument("--author-audio", action="store_true")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--animation-mode", choices=("human", "animal"), default="human"
    )
    mode_group.add_argument("--vbench-modes", action="store_true")
    args, requests = parse_video_requests(parser, image_only=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    audio = author_audio(config["author_audio"]) if args.author_audio else args.audio
    assets = load_assets(config)
    pipelines = {"human": load_pipeline("human", assets, config["sampling"])}

    for request in requests:
        mode = args.animation_mode
        if args.vbench_modes:
            fixture = Path(request["output"]).stem
            mode = "animal" if fixture in config["animal_fixtures"] else "human"
        seed = request["seed"]
        torch.manual_seed(seed)
        seed_device(seed)
        if mode not in pipelines:
            pipelines[mode] = load_pipeline(mode, assets, config["sampling"])
        if prepare_motion is not None:
            prepare_motion(pipelines[mode], mode, seed)
        generate(pipelines[mode], mode, request, audio, config["sampling"])


if __name__ == "__main__":
    main()
