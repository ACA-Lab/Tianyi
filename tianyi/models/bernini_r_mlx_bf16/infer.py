"""Generate Bernini-R video on CUDA from the published MLX BF16 checkpoint."""

import argparse
import fcntl
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.video_diffusion import read_requests


def prepare_checkpoint(config):
    import torch
    from huggingface_hub import snapshot_download

    from tianyi.models.bernini_r_mlx_bf16.convert import convert_bundle

    revisions = "-".join(config[key]["revision"] for key in ("model", "base"))
    cache = Path(torch.hub.get_dir()) / "bernini-r-mlx" / revisions
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache.is_dir():
            return cache
        source = Path(snapshot_download(**config["model"]))
        metadata = Path(snapshot_download(**config["base"]))
        with TemporaryDirectory(dir=cache.parent) as directory:
            bundle = Path(directory) / "bundle"
            shutil.copytree(metadata, bundle / "wan22_base")
            convert_bundle(
                source,
                metadata,
                bundle,
                expert_group_size=config.get("expert_group_size"),
            )
            bundle.rename(cache)
    return cache


def main(
    config_path=Path(__file__).with_name("config.json"),
    description=__doc__,
    *,
    device="cuda:0",
):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())

    import torch
    from bernini import attention
    from bernini.cli import (
        add_common_args,
        build_pipeline,
        generation_kwargs,
        resolve_system_prompt,
        setup_logging,
    )
    from bernini.parallel import init_parallel_state

    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    init_parallel_state(ulysses_size=1)
    attention._BACKEND = "sdpa"
    cache = prepare_checkpoint(config)
    parser = add_common_args(argparse.ArgumentParser())
    parser.set_defaults(**config["sampling"])
    args = parser.parse_args([])
    args.high_noise_ckpt = str(cache / "high_noise")
    args.low_noise_ckpt = str(cache / "low_noise")
    setup_logging()
    with TemporaryDirectory(prefix="bernini-config-") as directory:
        base = cache / "wan22_base"
        renderer = {
            **config["renderer"],
            "wan22_base": str(base),
            "transformer_config_path": str(base / "transformer/config.json"),
            "transformer_2_config_path": str(base / "transformer_2/config.json"),
        }
        (Path(directory) / "config.json").write_text(json.dumps(renderer))
        args.config = directory
        pipeline = build_pipeline(args, device)
        params = generation_kwargs(args)
        system_prompt = resolve_system_prompt({"task_type": args.task_type}, args)
        for request in requests:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            pipeline(
                request["prompt"],
                output_path=str(output),
                system_prompt=system_prompt,
                **{**params, "seed": request["seed"]},
            )


if __name__ == "__main__":
    main()
