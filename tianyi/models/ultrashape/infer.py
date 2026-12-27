"""Refine an object mesh from a matching RGBA view with UltraShape."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import infer_dit_refine
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from PIL import Image

COARSE_MODULE = "tianyi.models.hy3d_bench_2048.infer"


def refine(image, coarse, output):
    with Image.open(image) as view:
        if view.mode != "RGBA":
            raise ValueError("Use an RGBA view with a foreground alpha mask.")
    sources = json.loads(Path(__file__).with_name("config.json").read_text())
    config = OmegaConf.load(
        Path(infer_dit_refine.__file__).parent / "configs/infer_dit_refine.yaml"
    )
    encoder = config.model.params.conditioner_config.params.main_image_encoder
    encoder.kwargs.version = snapshot_download(**sources["dino"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        OmegaConf.save(config, work / "config.yaml")
        infer_dit_refine.run_inference(
            argparse.Namespace(
                image=str(image),
                mesh=str(coarse),
                output_dir=directory,
                ckpt=hf_hub_download(**sources["checkpoint"]),
                config=str(work / "config.yaml"),
                low_vram=False,
                remove_bg=False,
                scale=0.99,
                steps=50,
                num_latents=32768,
                chunk_size=8000,
                octree_res=1024,
                seed=42,
            )
        )
        (work / f"{image.stem}_refined.glb").replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--coarse", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    refine(args.image, args.coarse, args.output)


if __name__ == "__main__":
    main()
