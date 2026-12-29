"""Run the WanVideoWrapper image-to-video graph on Ascend 910B."""

import json
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

from tianyi.models.comfy_video import image_requests
from tianyi.platforms.Ascend_910B.comfy_wan import wan_workspace

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_models(call, prepare_transformer):
    model = call("22", block_swap_args=call("32"), lora=call("41"))
    prepare_transformer(model.model.diffusion_model)
    return model, call("11"), call("13"), call("21")


def save_video(frames, graph, fmt, metadata, target):
    options = graph["48"]["inputs"]
    args = [
        str(options[arg[0]]) if isinstance(arg, list) else arg
        for arg in fmt["main_pass"]
    ]
    prompt = json.dumps({"prompt": graph})
    for char in "\\;#=":
        prompt = prompt.replace(char, "\\" + char)
    metadata.write_text(";FFMETADATA1\ncomment=" + prompt)
    height, width = frames.shape[1:3]
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-i",
            str(metadata),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(options["frame_rate"]),
            "-i",
            "-",
            *args,
            "-metadata",
            "creation_time=now",
            str(target),
        ],
        input=np.clip(frames.numpy() * 255, 0, 255).astype(np.uint8).tobytes(),
        check=True,
    )


@torch.inference_mode()
def run(name, description, prepare_transformer, *, copy_input=False):
    requests = image_requests(description)
    model_dir = MODELS / name
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    with wan_workspace({"models": config["models"], "server_args": []}) as (
        work,
        nodes,
    ):
        import wan21_nodes.nodes as wan

        def call(key, **inputs):
            node = graph[key]
            cls = getattr(wan, node["class_type"])
            execute = getattr(cls(), cls.FUNCTION)
            return execute(**{**node["inputs"], **inputs})[0]

        model, t5, clip, vae = load_models(call, prepare_transformer)
        fmt = Path(wan.__file__).parent / "video_formats" / "h264-mp4.json"
        video_format = json.loads(fmt.read_text())
        for index, row in enumerate(requests):
            source = Path(row["image"])
            suffix = source.suffix if copy_input else ".png"
            target = work / "input" / f"input-{index:03d}{suffix}"
            if copy_input:
                shutil.copyfile(source, target)
            else:
                with Image.open(source) as image:
                    image.convert("RGB").save(target)
            graph["18"]["inputs"]["image"] = target.name
            graph["48"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
            graph["16"]["inputs"]["positive_prompt"] = row["prompt"]
            graph["27"]["inputs"]["seed"] = row["seed"]
            pixels = nodes.LoadImage().load_image(image=target.name)[0]
            text = call("16", t5=t5)
            image = call("17", clip=clip, vae=vae, image=pixels)
            samples = call("27", model=model, text_embeds=text, image_embeds=image)
            frames = call("28", vae=vae, samples=samples)
            save_video(
                frames, graph, video_format, work / "metadata.txt", Path(row["output"])
            )
