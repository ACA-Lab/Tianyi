"""Reconstruct sparse COLMAP cameras and points with VGGSfM."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from vggsfm.datasets.demo_loader import DemoLoader
from vggsfm.runners.runner import VGGSfMRunner
from vggsfm.utils.utils import seed_all_random_engines

SOURCE = Path("/opt/tianyi/vggsfm")


def load_runner(scene):
    spec = json.loads(Path(__file__).with_name("config.json").read_text())
    config = OmegaConf.load(SOURCE / "cfgs/demo.yaml")
    config.SCENE_DIR = str(scene)
    config.resume_ckpt = hf_hub_download(**spec["checkpoint"])
    config.auto_download_ckpt = False
    config.load_gt = False
    config.viz_visualize = False
    config.gr_visualize = False
    OmegaConf.set_struct(config, False)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    seed_all_random_engines(spec["seed"])
    return VGGSfMRunner(config)


def reconstruct(runner, scene, output):
    data = DemoLoader(
        SCENE_DIR=str(scene),
        img_size=runner.cfg.img_size,
        normalize_cameras=False,
        load_gt=False,
    )
    sequence = data.sequence_list[0]
    batch, paths = data.get_data(sequence_name=sequence, return_path=True)
    output.mkdir(parents=True, exist_ok=True)
    runner.run(
        batch["image"],
        masks=batch["masks"],
        original_images=batch["original_images"],
        image_paths=paths,
        crop_params=batch["crop_params"],
        seq_name=sequence,
        output_dir=str(output),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", required=True, type=Path, help="Directory containing images/"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    reconstruct(load_runner(args.scene), args.scene, args.output_dir)


if __name__ == "__main__":
    main()
