"""Generate a clip with the InfiniteZoom LoRA and Genmo's Mochi sampler."""

import json
from pathlib import Path

import torch
from genmo.lib.progress import progress_bar
from genmo.lib.utils import save_video
from genmo.mochi_preview.pipelines import (
    DecoderModelFactory,
    DitModelFactory,
    MochiSingleGPUPipeline,
    T5ModelFactory,
    cast_dit,
    linear_quadratic_schedule,
)
from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = download_files(**config["base"])
    adapter = (
        Path(snapshot_download(**config["adapter"]))
        / "infinite-zoom-mochi-2000.lora.safetensors"
    )
    pipe = MochiSingleGPUPipeline(
        text_encoder_factory=T5ModelFactory(
            model_dir=snapshot_download(**config["text_encoder"])
        ),
        dit_factory=DitModelFactory(
            model_path=str(base / "dit.safetensors"),
            lora_path=str(adapter),
            model_dtype="bf16",
            attention_mode="sdpa",
        ),
        decoder_factory=DecoderModelFactory(
            model_path=str(base / "decoder.safetensors")
        ),
        cpu_offload=True,
        decode_type="tiled_spatial",
        decode_args={"overlap": 8},
        fast_init=False,
        strict_load=False,
    )
    cast_dit(pipe.dit, torch.bfloat16)
    steps = config["sampling"]["num_inference_steps"]
    sigmas = linear_quadratic_schedule(steps, config["threshold_noise"])
    with progress_bar(type="tqdm"):
        for row in requests:
            frames = pipe(
                prompt=row["prompt"],
                seed=row["seed"],
                sigma_schedule=sigmas,
                cfg_schedule=[config["guidance_scale"]] * steps,
                **config["sampling"],
            )[0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
