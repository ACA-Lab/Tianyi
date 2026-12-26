"""Generate video and audio from a reference image with VBVR-LTX 2.3."""

import json
from pathlib import Path

import torch
from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoPipeline, ModelConfig
from diffsynth.utils.data.media_io_ltx2 import write_video_audio_ltx2
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests


def load_pipeline(config, *, device="cuda"):
    base = download_files(**config["base"])
    gemma = download_files(**config["gemma"])
    placement = {
        "offload_dtype": torch.bfloat16,
        "offload_device": "cpu",
        "onload_dtype": torch.bfloat16,
        "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": device,
        "computation_dtype": torch.bfloat16,
        "computation_device": device,
    }
    shards = [
        str(gemma / filename)
        for filename in sorted(config["gemma"]["files"])
        if filename.endswith(".safetensors")
    ]
    models = [ModelConfig(path=shards, **placement)]
    models.extend(
        ModelConfig(path=str(base / filename), **placement)
        for filename in config["base"]["files"]
    )
    pipe = LTX2AudioVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=models,
        tokenizer_config=ModelConfig(path=str(gemma)),
        vram_limit=35.0,
    )
    pipe.load_lora(pipe.dit, hf_hub_download(**config["lora"]), alpha=1.0)
    return pipe


def main(*, device="cuda"):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    size = (sampling["width"], sampling["height"])
    pipe = load_pipeline(config, device=device)
    with torch.inference_mode():
        for request in requests:
            with Image.open(request["image"]) as source:
                image = source.convert("RGB").resize(size)
            video, audio = pipe(
                prompt=request["prompt"],
                input_images=[image],
                seed=request["seed"],
                **sampling,
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_video_audio_ltx2(
                video=video,
                audio=audio,
                output_path=str(output),
                fps=config["fps"],
                audio_sample_rate=pipe.audio_vocoder.output_sampling_rate,
            )


if __name__ == "__main__":
    main()
