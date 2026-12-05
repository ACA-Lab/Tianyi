"""Generate an equirectangular panorama with HunyuanWorld-1 PanoDiT-Text."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import torch
from huggingface_hub import hf_hub_download, snapshot_download

CONFIG = Path(__file__).with_name("config.json")


def prepare_source(work, revision):
    archive = work / "hunyuanworld.tar.gz"
    urlretrieve(
        f"https://codeload.github.com/Tencent-Hunyuan/HunyuanWorld-1.0/tar.gz/{revision}",
        archive,
    )
    source = f"HunyuanWorld-1.0-{revision}/hy3dworld/models"
    # These two modules contain the text panorama pipeline and its FLUX parent.
    subprocess.run(
        [
            "tar",
            "-xzf",
            archive,
            "-C",
            work,
            "--strip-components=1",
            f"{source}/pano_generator.py",
            f"{source}/pipelines.py",
        ],
        check=True,
    )


def generate(config, prompt, seed, work):
    prepare_source(work, config["source_revision"])
    sys.path.insert(0, str(work))
    from hy3dworld.models.pano_generator import Text2PanoramaPipelines

    base = snapshot_download(**config["base"])
    lora = Path(hf_hub_download(**config["lora"]))
    pipeline = Text2PanoramaPipelines.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipeline.load_lora_weights(
        str(lora.parent), weight_name=lora.name, torch_dtype=torch.bfloat16
    )
    pipeline.fuse_lora()
    pipeline.unload_lora_weights()
    pipeline.enable_model_cpu_offload()
    pipeline.enable_vae_tiling()
    return pipeline(
        prompt,
        negative_prompt="",
        generator=torch.Generator("cpu").manual_seed(seed),
        **config["sampling"],
    ).images[0]


def main():
    config = json.loads(CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=config["prompt"])
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--output", type=Path, default=Path("/outputs/panorama.png"))
    args = parser.parse_args()

    with TemporaryDirectory(prefix="hunyuanworld-") as directory:
        image = generate(config, args.prompt, args.seed, Path(directory))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)


if __name__ == "__main__":
    main()
