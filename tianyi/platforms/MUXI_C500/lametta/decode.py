"""Decode Lametta latents on CPU in FP16."""

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from diffusers.image_processor import VaeImageProcessor


@torch.inference_mode()
def decode(batch):
    vae = AutoencoderKL.from_pretrained(batch[0].parent, torch_dtype=torch.float16)
    processor = VaeImageProcessor()
    for path in batch:
        latent, output = torch.load(path, map_location="cpu", weights_only=True)
        pixels = vae.decode(latent, return_dict=False)[0]
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        processor.postprocess(pixels, output_type="pil")[0].save(output)


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.pt"))
    workers = min(8, len(files))
    if workers == 1:
        decode(files)
    elif workers:
        batches = [files[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(decode, batches))
