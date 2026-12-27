"""Animate a reference image with the Wan2.1 camera push-in LoRA."""

import json
from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import image_requests
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import lookup, wan_workspace
from tianyi.platforms.Ascend_910B.ltx_video_combine import save_silent_video


def main():
    requests = image_requests(__doc__)
    root = (
        Path(__file__).resolve().parents[3] / "models" / "wan21_motion_camera_push_in"
    )
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    sampler = graph["3"]["inputs"]
    video = graph["30"]["inputs"]
    with wan_workspace(config, sampler["sampler_name"]) as (work, _):
        import folder_paths

        folder_paths.set_input_directory(str(work / "input"))
        models = {}
        for i, request in enumerate(requests):
            name = f"input-{i:03d}.png"
            with Image.open(request["image"]) as image:
                image.convert("RGB").save(work / "input" / name)
            graph["52"]["inputs"]["image"] = name
            graph["6"]["inputs"]["text"] = config["prompt_prefix"] + request["prompt"]
            sampler["seed"] = request["seed"]
            frames = render_frames(
                graph, lookup, models, save_node="30", cache_keys=("49", "54", "7")
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_silent_video(
                frames,
                output,
                video["frame_rate"],
                pix_fmt=video["pix_fmt"],
                crf=video["crf"],
                prompt=graph if video["save_metadata"] else None,
            )


if __name__ == "__main__":
    main()
