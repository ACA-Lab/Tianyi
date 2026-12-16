"""Generate five-second videos with Kandinsky 5.0 I2V Lite."""

import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from kandinsky import get_video_pipeline
from omegaconf import OmegaConf

from tianyi.models.video_diffusion import read_requests

AUTHOR_CONFIG = Path("/opt/tianyi/kandinsky-5/configs/k5_lite_i2v_5s_sft_sd.yaml")


def generate(requests, device):
    torch.set_num_threads(8)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = config["weights"]
    native = OmegaConf.load(AUTHOR_CONFIG)
    native.model.checkpoint_path = hf_hub_download(**weights["dit"])
    native.model.vae.checkpoint_path = snapshot_download(**weights["vae"])
    native.model.text_embedder.qwen.checkpoint_path = snapshot_download(
        **weights["qwen"]
    )
    native.model.text_embedder.clip.checkpoint_path = snapshot_download(
        **weights["clip"]
    )

    with TemporaryDirectory(prefix="kandinsky-") as directory:
        work = Path(directory)
        config_path = work / AUTHOR_CONFIG.name
        OmegaConf.save(native, config_path)
        pipeline = get_video_pipeline(
            device_map=dict.fromkeys(("dit", "vae", "text_embedder"), device),
            cache_dir=str(work / "cache"),
            conf_path=str(config_path),
            **config["pipeline"],
        )
        for request in requests:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            pipeline(
                text=request["prompt"],
                image=str(request["image"]),
                seed=request["seed"],
                save_path=str(output),
                **config["sampling"],
            )


def main(device="cuda:0"):
    requests = read_requests(__doc__, image_conditioned=True)
    if len(requests) != 15:
        generate(requests, device)
        return

    # The VAE samples before the per-prompt seed is set. Preserve the three
    # independent RNG streams and the original order within each VBench shard.
    context = multiprocessing.get_context("spawn")
    for index in range(3):
        worker = context.Process(target=generate, args=(requests[index::3], device))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"Kandinsky shard {index} exited with {worker.exitcode}")


if __name__ == "__main__":
    main()
