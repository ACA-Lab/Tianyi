"""Create a poster after rewriting its prompt using the publisher’s Qwen agent."""

import json
import runpy
from pathlib import Path

import torch
from diffusers import FluxPipeline, FluxTransformer2DModel
from huggingface_hub import snapshot_download
from torch.hub import download_url_to_file, get_dir

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests


def download_author_script(source):
    directory = Path(get_dir()) / "postercraft" / source["revision"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in source["files"].items():
        target = directory / name
        if not target.is_file():
            url = f"https://raw.githubusercontent.com/ephemeral182/PosterCraft/{source['revision']}/{name}"
            download_url_to_file(url, str(target), hash_prefix=digest)
    return directory / "inference_offload.py"


def load_caption_agent(config, device, author_script=None):
    if author_script is None:
        author_script = download_author_script(config["author"])
    agent = runpy.run_path(str(author_script))["QwenRecapAgent"]
    return agent(snapshot_download(**config["caption_model"]), device=device)


def main(*, device="cuda:0", author_script=None):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    device = torch.device(device)
    captioner = load_caption_agent(config, device, author_script)
    transformer = FluxTransformer2DModel.from_pretrained(
        snapshot_download(**config["transformer"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe = FluxPipeline.from_pretrained(
        download_files(**config["base"]),
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.enable_model_cpu_offload(device=device)
    for request in requests:
        prompt = captioner.recap_prompt(request["prompt"])
        generator = torch.Generator(device=device).manual_seed(request["seed"])
        with torch.inference_mode():
            image = pipe(
                prompt=prompt, generator=generator, **config["sampling"]
            ).images[0]
        output = Path(request["output"])
        output.parent.mkdir(exist_ok=True, parents=True)
        image.save(output)


if __name__ == "__main__":
    main()
