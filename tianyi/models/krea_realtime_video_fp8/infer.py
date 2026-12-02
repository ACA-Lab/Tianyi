"""Generate videos using Krea's A100-adapted causal sampler on two GPUs."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

AUTHOR = Path("/opt/krea")


def prepare_paths(work, config):
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors.torch import save_file

    transformer = Path(snapshot_download(**config["transformer"]))
    conditioning = Path(snapshot_download(**config["conditioning"]))
    target = hf_hub_download(**config["target"])
    (work / "Wan2.1-T2V-14B").symlink_to(transformer, target_is_directory=True)
    wan = work / "Wan2.1-T2V-1.3B"
    wan.mkdir()
    (wan / "google").symlink_to(conditioning / "google", target_is_directory=True)
    (wan / "Wan2.1_VAE.pth").symlink_to(conditioning / "Wan2.1_VAE.pth")
    # The author's T5 loader consumes safetensors; retain the exact Wan tensor values.
    state = torch.load(
        conditioning / "models_t5_umt5-xxl-enc-bf16.pth",
        map_location="cpu",
        weights_only=True,
    )
    state = state.get("state_dict", state)
    save_file(
        {k: v.contiguous() for k, v in state.items()},
        str(wan / "models_t5_umt5-xxl-enc-bf16.safetensors"),
    )
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(row) for row in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --output")
    for req in requests:
        req["output"] = Path(req["output"]).resolve()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    from omegaconf import OmegaConf

    from .placement import shard

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        target = prepare_paths(work, config)
        os.environ["MODEL_FOLDER"] = str(work)
        os.chdir(AUTHOR)
        from release_server import GenerateParams, load_all, load_merge_config
        from sample import sample_videos

        settings = load_merge_config("configs/self_forcing_server_14b.yaml")
        settings.checkpoint_path = target
        settings.enable_fp8 = False
        cfg = work / "config.yaml"
        OmegaConf.save(settings, cfg)
        models = load_all(settings)
        shard(models)
        for index, request in enumerate(requests):
            prompt = request["prompt"]
            dest = request["output"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            stage = work / str(index)
            params = GenerateParams(
                prompt=prompt, seed=request["seed"], **config["sampling"]
            )
            result = sample_videos(
                [prompt],
                config_path=str(cfg),
                output_dir=str(stage),
                params=params,
                models=models,
                save_videos=True,
                fps=config["fps"],
            )
            shutil.move(result[0]["video_path"], dest)


if __name__ == "__main__":
    main()
