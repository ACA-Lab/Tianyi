"""Generate a Voyager video from an image and a synthetic planar camera path."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pyexr
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests


def prepare_conditions(image_path, folder, *, width, height, frames):
    source = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if source is None:
        raise ValueError(f"Unable to read {image_path}")
    image = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
    reference = folder / "reference.png"
    depth = folder / "depth.exr"
    mask = folder / "mask.png"
    cv2.imwrite(str(reference), image)
    pyexr.write(str(depth), np.ones((height, width), dtype=np.float32))
    cv2.imwrite(str(mask), np.full((height, width), 255, dtype=np.uint8))

    renders = []
    zoom = 1.06
    for index in range(frames):
        shift = round((index / (frames - 1) - 0.5) * 0.04 * width)
        transform = np.float32(
            [
                [zoom, 0, (1 - zoom) * width / 2 + shift],
                [0, zoom, round((1 - zoom) * height / 2)],
            ]
        )
        render = cv2.warpAffine(
            image, transform, (width, height), flags=cv2.INTER_LINEAR
        )
        path = folder / f"render_{index:04d}.png"
        cv2.imwrite(str(path), render)
        renders.append((str(path), str(depth)))

    return {
        "ref_images": [(str(reference), str(depth))],
        "partial_cond": renders,
        "partial_mask": [(str(mask), str(mask))] * frames,
    }


def crop_rgb(source, output, width, height, *, encoder="ffmpeg"):
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            encoder,
            "-y",
            "-v",
            "error",
            "-i",
            source,
            "-vf",
            f"crop={width}:{height}:0:0",
            "-vsync",
            "0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )


def generate(config, requests, work, *, crop_encoder="ffmpeg", prepare_request=None):
    models = work / "checkpoints"
    models.mkdir()
    vae = Path(snapshot_download(**config["vae"]))
    vae_dir = "hunyuan-video-i2v-720p"
    (models / vae_dir).symlink_to(vae / vae_dir, target_is_directory=True)
    for key, name in (("llava", "text_encoder_i2v"), ("clip", "text_encoder_2")):
        (models / name).symlink_to(
            snapshot_download(**config[key]), target_is_directory=True
        )
    weight = hf_hub_download(**config["checkpoint"])

    os.environ["MODEL_BASE"] = str(models)
    from voyager.config import parse_args
    from voyager.inference import HunyuanVideoSampler
    from voyager.utils.file_utils import save_videos_grid

    sys.argv = [
        sys.argv[0],
        "--model-base",
        str(models),
        "--i2v-dit-weight",
        weight,
        *config["arguments"],
    ]
    sampler = HunyuanVideoSampler.from_pretrained(models, args=parse_args())
    args = sampler.args
    height, width = args.video_size
    for request in requests:
        with TemporaryDirectory(dir=work) as directory:
            case = Path(directory)
            conditions = prepare_conditions(
                request["image"],
                case,
                width=width,
                height=height,
                frames=args.video_length,
            )
            if prepare_request is not None:
                prepare_request(sampler, request)
            result = sampler.predict(
                prompt=request["prompt"],
                height=height,
                width=width,
                video_length=args.video_length,
                seed=request["seed"],
                negative_prompt=args.neg_prompt,
                infer_steps=args.infer_steps,
                guidance_scale=args.cfg_scale,
                num_videos_per_prompt=1,
                flow_shift=args.flow_shift,
                batch_size=1,
                embedded_guidance_scale=args.embedded_cfg_scale,
                i2v_mode=args.i2v_mode,
                i2v_resolution=args.i2v_resolution,
                i2v_image_path=args.i2v_image_path,
                i2v_condition_type=args.i2v_condition_type,
                i2v_stability=args.i2v_stability,
                ulysses_degree=args.ulysses_degree,
                ring_degree=args.ring_degree,
                **conditions,
            )
            composite = case / "rgb-depth.mp4"
            save_videos_grid(result["samples"][0].unsqueeze(0), str(composite), fps=24)
            crop_rgb(
                composite, Path(request["output"]), width, height, encoder=crop_encoder
            )


def main(*, crop_encoder="ffmpeg", prepare_request=None):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with TemporaryDirectory(prefix="voyager-") as directory:
        generate(
            config,
            requests,
            Path(directory),
            crop_encoder=crop_encoder,
            prepare_request=prepare_request,
        )


if __name__ == "__main__":
    main()
