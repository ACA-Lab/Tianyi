"""Generate an untextured mesh with Tencent's 2,048-token HY3D-Bench baseline."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from baselines.core.utils import get_config_from_file
from baselines.scripts_infer import infer
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf


def reconstruct(images, output, pipeline_target=None, *, seed_device=torch.cuda):
    sources = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**sources["checkpoint"])
    author_config = Path(infer.__file__).parents[1] / "configs/baseline_2048token.yaml"
    config = get_config_from_file(str(author_config))
    params = config.model.params
    params.ckpt_path = None
    params.first_stage_config.params.ckpt_path = hf_hub_download(**sources["vae"])
    params.cond_stage_config.params.main_image_encoder.kwargs.version = (
        snapshot_download(**sources["dino"])
    )
    if pipeline_target is not None:
        params.pipeline_cfg.target = pipeline_target
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    seed_device.manual_seed_all(42)

    image = images["front"].resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        OmegaConf.save(config, work / "config.yaml")
        inputs = work / "images.json"
        inputs.write_text(json.dumps({"file_list": [str(image)]}))
        infer.main(
            argparse.Namespace(
                config=str(work / "config.yaml"),
                ckpt_path=checkpoint,
                data_file=str(inputs),
                data_root=None,
                output_dir=str(work),
                log_file=str(work / "inference.log"),
                num_workers=0,
                num_steps=12,
            )
        )
        (work / (image.stem + ".glb")).replace(output)


def main(reconstruct_mesh=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruct_mesh({"front": args.image}, args.output)


if __name__ == "__main__":
    main()
