"""Edit a 16-frame video with VidToMe token merging and DDIM inversion."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from transformers import CLIPTextModel, CLIPTokenizer
from vidtome.generate import Generator
from vidtome.invert import Inverter
from vidtome.utils import get_frame_ids, seed_everything


def clip_checkpoint():
    return snapshot_download(
        "openai/clip-vit-large-patch14",
        revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )


def load_model(*, device="cuda"):
    repo = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    revision = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
    weights = hf_hub_download(
        repo, "v1-5-pruned-emaonly.safetensors", revision=revision
    )
    config = hf_hub_download(repo, "v1-inference.yaml", revision=revision)
    clip = clip_checkpoint()
    encoder = CLIPTextModel.from_pretrained(clip, torch_dtype=torch.float16)
    tokenizer = CLIPTokenizer.from_pretrained(clip)
    # The scored run used Diffusers 0.36's single-file YAML conversion; a cached
    # Diffusers model_index.json would select a different conversion path.
    with TemporaryDirectory() as conversion_cache:
        pipe = StableDiffusionPipeline.from_single_file(
            weights,
            original_config=config,
            cache_dir=conversion_cache,
            local_files_only=True,
            torch_dtype=torch.float16,
            text_encoder=encoder,
            tokenizer=tokenizer,
            safety_checker=None,
            feature_extractor=None,
        ).to(device)
    return pipe, DDIMScheduler.from_config(pipe.scheduler.config), weights


@torch.inference_mode()
def edit(model, video, source_prompt, edit_prompt, seed, output, *, device="cuda"):
    pipe, scheduler, weights = model
    config = OmegaConf.load(Path(__file__).with_name("sampling.json"))
    config.device = device
    config.input_path = str(video.resolve())
    config.model_key = weights
    config.inversion.prompt = source_prompt
    config.generation.prompt = {"edit": edit_prompt}
    config.seed = seed
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        config.work_dir = temp
        config.generation.output_path = str(output)
        seed_everything(seed)
        inverter = Inverter(pipe, scheduler, config)
        inverter(config.input_path, config.inversion.save_path)
        generator = Generator(pipe, scheduler, config)
        frames = get_frame_ids(config.generation.frame_range, None)
        generator(
            config.input_path,
            config.generation.latents_path,
            str(output),
            frame_ids=frames,
        )
    return output / "edit"


def main(load=load_model, edit_video=edit):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--source-prompt", required=True)
    parser.add_argument("--edit-prompt", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    edit_video(
        load(),
        args.video,
        args.source_prompt,
        args.edit_prompt,
        args.seed,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
