"""Run one Wan-Dancer stage on a pair of MLU590 cards."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401
from PIL import Image

from tianyi.platforms.MLU_590.wan_dancer import parallel


def features_from(path):
    return torch.from_numpy(np.load(path)).to(dtype=torch.bfloat16, device="mlu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("global", "local"))
    parser.add_argument("config", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    requests = json.loads(args.requests.read_text())
    sampling = config["sampling"]
    height, width = sampling["target_height"], sampling["target_width"]
    fps = sampling["input_fps"]
    music = str(args.work / "music.wav")
    parallel.bind_worker()
    from gen_video import gen_video_global, gen_video_local

    runner = gen_video_global if args.stage == "global" else gen_video_local
    pipe = runner.init_dit_model(args)
    rank_zero = dist.get_rank() == 0

    if args.stage == "global":
        feature_file = args.work / "music_features.npy"
        if rank_zero:
            runner.get_music_base_feature(music, str(feature_file), fps=fps)
        dist.barrier()
        features = features_from(feature_file)

    for request in requests:
        image = request["image"]
        folder = args.work / str(request["index"])
        folder.mkdir(exist_ok=True)
        preview = str(folder / "global.mp4")
        parameters = {
            **sampling,
            "max_pixels": height * width,
            "seed": request["seed"],
            "interp_mode": "bilinear",
            "enable_music_inject": True,
            "enable_refimage": True,
            "refimage_path": image,
            "enable_dynamicfps": True,
            "enable_skip_layer": True,
        }
        if args.stage == "global":
            runner.gen_video_single(
                pipe,
                request["prompt"],
                {
                    **parameters,
                    "img_path": image,
                    "music_path": music,
                    "music_feature": features,
                    "save_video_path": preview,
                    "num_inference_steps": config["global_steps"],
                    "enable_global": True,
                    "enable_vae_decode_framewise": True,
                    "enable_unimodel": True,
                },
            )
        else:
            duration = config["music"]["seconds"]
            frames, masks = runner.process_global_video_firstlastframe(
                preview, height, width, int(duration * fps)
            )
            if min(frames[0][0].size) < 512:
                with Image.open(image) as source:
                    frames[0][0], _ = runner.crop_and_resize(
                        source, target_height=height, target_width=width
                    )
            if rank_zero:
                runner.get_music_clip_149f(music, str(folder))
                runner.get_music_features(str(folder))
            dist.barrier()
            (clip,) = folder.glob("*.wav")
            raw = str(folder / "local.mp4")
            runner.gen_video_single(
                pipe,
                request["prompt"],
                {
                    **parameters,
                    "music_path": str(clip),
                    "music_feature": features_from(
                        clip.with_name(clip.stem + "_librosa_feature.npy")
                    ),
                    "save_video_path": raw,
                    "keyframes": frames[0],
                    "keyframes_mask": masks[0],
                    "num_inference_steps": config["local_steps"],
                },
            )
            if rank_zero:
                output = Path(request["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        raw,
                        "-i",
                        music,
                        "-t",
                        str(duration - 0.2),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "medium",
                        "-crf",
                        "23",
                        "-r",
                        str(fps),
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-shortest",
                        output,
                    ],
                    check=True,
                )
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
