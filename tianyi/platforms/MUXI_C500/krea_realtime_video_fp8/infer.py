"""Generate 102-frame clips with Krea Realtime Video FP8 on two MetaX C500s."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from tianyi.models.krea_realtime_video_fp8 import infer
from tianyi.models.krea_realtime_video_fp8.placement import shard
from tianyi.platforms.MUXI_C500.krea_realtime_video.infer import (
    context_attention,
    context_length,
)
from tianyi.platforms.MUXI_C500.video_screen import VideoScreen


def load_pipeline(work, config):
    target = infer.prepare_paths(work, config)
    os.environ["MODEL_FOLDER"] = str(work)
    os.environ["KREA_TEXT_DEVICE"] = "cuda:1"
    os.environ["DISABLE_SAGEATTENTION"] = "1"
    os.chdir(infer.AUTHOR)

    from flash_attn import flash_attn_func
    from release_server import load_all, load_merge_config
    from wan.modules import attention, causal_model

    # Krea imports the FA2 function inside its optional FA3 import block.
    attention.flash_attn_func = flash_attn_func
    causal_model.get_block_mask = context_length
    causal_model.flex_attention = context_attention

    settings = load_merge_config("configs/self_forcing_server_14b.yaml")
    settings.checkpoint_path = target
    settings.enable_fp8 = False
    path = work / "config.yaml"
    OmegaConf.save(settings, path)
    models = load_all(settings)
    shard(models)
    return models, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --output")

    for row in requests:
        row["output"] = Path(row["output"]).resolve()
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    screen = VideoScreen()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        models, path = load_pipeline(work, config)
        from release_server import GenerateParams
        from sample import sample_videos

        for index, row in enumerate(requests):
            prompt = row["prompt"]
            result = sample_videos(
                [prompt],
                config_path=str(path),
                output_dir=str(work / str(index)),
                params=GenerateParams(
                    prompt=prompt, seed=row["seed"], **config["sampling"]
                ),
                models=models,
                save_videos=True,
                fps=config["fps"],
            )
            video = result[0]["video_path"]
            screen.check(video, expected_frames=102)
            row["output"].parent.mkdir(parents=True, exist_ok=True)
            shutil.move(video, row["output"])


if __name__ == "__main__":
    main()
