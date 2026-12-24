"""Edit a 73-frame video with Ditto's global Wan2.1-VACE adapter."""

import argparse
import json
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffsynth import VideoData, save_video
from diffsynth.models import wan_video_dit
from diffsynth.pipelines import wan_video_new
from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.platforms.MLU_590.ditto.rope import VideoRotaryEmbedding

CONFIG = Path(__file__).with_name("config.json")


def configure_device():
    # Ditto uses CUDA helpers to manage weight transfers between denoising steps.
    torch.mlu.set_device(0)
    torch.cuda.is_available = lambda: False
    torch.cuda.empty_cache = torch.mlu.empty_cache
    torch.cuda.synchronize = torch.mlu.synchronize
    torch.cuda.mem_get_info = lambda device=None: torch.mlu.mem_get_info()

    embedding = wan_video_dit.sinusoidal_embedding_1d

    def time_embedding(dim, position):
        return embedding(dim, position.cpu()).to(position.device)

    wan_video_dit.sinusoidal_embedding_1d = time_embedding
    wan_video_new.sinusoidal_embedding_1d = time_embedding
    wan_video_dit.rope_apply = VideoRotaryEmbedding()


def load_pipeline(config):
    base = Path(snapshot_download(**config["base"]))
    shards = sorted(
        str(path) for path in base.glob("diffusion_pytorch_model-*.safetensors")
    )
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="mlu",
        model_configs=[
            ModelConfig(path=shards, offload_device="cpu"),
            ModelConfig(
                path=str(base / "models_t5_umt5-xxl-enc-bf16.pth"), offload_device="cpu"
            ),
            ModelConfig(path=str(base / "Wan2.1_VAE.pth"), offload_device="cpu"),
        ],
        tokenizer_config=ModelConfig(path=str(base / "google/umt5-xxl")),
        redirect_common_files=False,
    )
    pipe.load_lora(pipe.vace, hf_hub_download(**config["adapter"]), alpha=1.0)
    pipe.enable_vram_management(vram_limit=16)
    return pipe


def edit_videos(requests):
    config = json.loads(CONFIG.read_text())
    sample = config["sampling"]
    torch.set_num_threads(8)
    configure_device()
    pipe = load_pipeline(config)
    for request in requests:
        frames = VideoData(
            request["video"], height=sample["height"], width=sample["width"]
        )
        if len(frames) != sample["num_frames"]:
            raise ValueError(
                f"Expected {sample['num_frames']} input frames in {request['video']}"
            )
        result = pipe(
            prompt=request["prompt"],
            seed=request["seed"],
            vace_video=[frames[index] for index in range(len(frames))],
            **sample,
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_video(result, str(output), fps=20, quality=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    edit_videos([vars(parser.parse_args())])


if __name__ == "__main__":
    main()
