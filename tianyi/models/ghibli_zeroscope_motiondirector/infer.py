"""Generate a video with the Ghibli Zeroscope spatial and temporal adapters."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import snapshot_download
from utils.infer_utils.latent_utils import prepare_input_latents
from utils.infer_utils.model_utils import initialize_pipeline

from tianyi.models.video_diffusion import read_requests, write_video


def load_pipeline(config, *, device="cuda"):
    base = Path(snapshot_download(**config["base"]))
    target = Path(snapshot_download(**config["checkpoint"]))
    # MotionDirector takes one Diffusers directory. This checkpoint supplies its own VAE.
    with TemporaryDirectory() as folder:
        model = Path(folder)
        for component in (
            "model_index.json",
            "scheduler",
            "tokenizer",
            "text_encoder",
            "unet",
        ):
            (model / component).symlink_to(base / component)
        (model / "vae").symlink_to(target / "vae")
        pipe = initialize_pipeline(
            str(model),
            device=device,
            spatial_lora_path=str(target / "spatial/lora"),
            temporal_lora_path=str(target / "temporal/lora"),
            is_multi=True,
            **config["adapters"],
        )
    return pipe, target / "cached_latents/cached_0.pt"


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(8)
    pipe, cached_latents = load_pipeline(config)
    sampling = config["sampling"]
    for row in requests:
        seed = row["seed"]
        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.float16):
            latents = prepare_input_latents(
                pipe,
                1,
                sampling["num_frames"],
                sampling["height"],
                sampling["width"],
                str(cached_latents),
                config["noise_prior"],
                "cuda",
            )
            frames = pipe(
                prompt=[row["prompt"]],
                negative_prompt=[config["negative_prompt"]],
                latents=latents,
                generator=torch.Generator("cpu").manual_seed(seed),
                **sampling,
            ).frames[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        pixels = (np.asarray(frames, dtype=np.float32) * 255).round().astype(np.uint8)
        write_video(pixels, output, config["fps"])


if __name__ == "__main__":
    main()
