"""Generate four-second audio-video clips with the distilled MagiHuman FP8 checkpoint."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files

CONFIG = Path(__file__).with_name("config.json")


def prepare_pipeline_config(config, work):
    text = work / "t5gemma"
    text.mkdir()
    for source in config["text_encoder"]:
        weights = download_files(**source)
        for name in source["files"]:
            (text / name).symlink_to(weights / name)

    audio = download_files(**config["audio_encoder"])
    checkpoint = Path(snapshot_download(**config["weights"])) / "distill_fp8"
    vae = Path(snapshot_download(**config["video_vae"]))
    turbo = Path(snapshot_download(**config["turbo_vae"])) / "turbo_vae"
    return {
        "engine_config": {"load": str(checkpoint), "distill": True, "cp_size": 1},
        "evaluation_config": {
            "cfg_number": 1,
            "num_inference_steps": 8,
            "audio_model_path": str(audio),
            "txt_model_path": str(text),
            "vae_model_path": str(vae),
            "use_turbo_vae": True,
            "student_config_path": str(turbo / "TurboV3-Wan22-TinyShallow_7_7.json"),
            "student_ckpt_path": str(turbo / "checkpoint-340000.ckpt"),
        },
    }


def load_pipeline():
    from inference.common import parse_config
    from inference.infra import initialize_infra
    from inference.model.dit import get_dit
    from inference.pipeline import MagiPipeline

    initialize_infra()
    cfg = parse_config()
    model = get_dit(cfg.arch_config, cfg.engine_config)
    return MagiPipeline(model, cfg.evaluation_config)


def generate(requests, *, loader=load_pipeline):
    for request in requests:
        request["output"] = Path(request["output"]).resolve()
    config = json.loads(CONFIG.read_text())

    with TemporaryDirectory() as directory:
        work = Path(directory)
        settings = work / "magi.json"
        settings.write_text(json.dumps(prepare_pipeline_config(config, work)))
        sys.argv = [sys.argv[0], "--config-load-path", str(settings)]

        # The publisher's muxer writes temporary video and audio files in cwd.
        cwd = Path.cwd()
        os.chdir(work)
        try:
            pipe = loader()
            for index, request in enumerate(requests):
                clip = pipe.run_offline(
                    prompt=request["prompt"],
                    image=None,
                    audio=None,
                    save_path_prefix=str(work / f"clip_{index}"),
                    seed=request["seed"],
                    seconds=4,
                    br_width=448,
                    br_height=256,
                )
                output = request["output"]
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(clip, output)
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            os.chdir(cwd)


def main(*, loader=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests", type=Path, help="Read prompt, seed and output from JSON Lines"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="/outputs/magihuman.mp4")
    args = parser.parse_args()

    if args.requests:
        requests = [
            json.loads(line)
            for line in args.requests.read_text().splitlines()
            if line.strip()
        ]
    elif args.prompt:
        requests = [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]
    else:
        parser.error("Pass --prompt or --requests.")
    generate(requests, loader=loader)


if __name__ == "__main__":
    main()
