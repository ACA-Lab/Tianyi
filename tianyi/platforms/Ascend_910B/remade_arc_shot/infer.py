"""Generate a 49-frame camera move with Remade Arc Shot."""

import json
import shutil
from pathlib import Path

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.remade_wan import generate


def save_video(frames, graph, folder, target):
    from comfy_api.latest._io import HiddenHolder
    from comfy_extras.nodes_video import CreateVideo, SaveVideo

    video = CreateVideo.execute(images=frames, fps=graph["14"]["inputs"]["fps"])[0]
    SaveVideo.hidden = HiddenHolder("15", graph, None, None, None, None)
    SaveVideo.execute(**{**graph["15"]["inputs"], "video": video})
    (clip,) = folder.glob("*.mp4")
    shutil.move(clip, target)


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    root = Path(__file__).resolve().parents[3] / "models/remade_arc_shot"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    generate(config, graph, requests, save_video)


if __name__ == "__main__":
    main()
