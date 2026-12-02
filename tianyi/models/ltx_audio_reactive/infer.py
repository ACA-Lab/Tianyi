"""Generate audio-reactive LTX 2.3 videos with the frozen ComfyUI graph."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_clip

HERE = Path(__file__).resolve().parent


def audio_prompt(scene):
    scene = scene.strip()
    if not scene.endswith((".", "!", "?")):
        scene += "."
    return (
        f"A continuous audio-reactive video, audio-reactive. Phase 1: {scene} "
        "Phase 2: the same subject and scene pulse visibly with the reference audio beat. "
        "Phase 3: the motion develops in rhythm while preserving that subject and scene. "
        "Phase 4: the motion resolves in synchrony with the music."
    )


def configure_graph(graph, index, image_name, request):
    graph["30"]["inputs"]["image"] = image_name
    graph["5"]["inputs"]["text"] = audio_prompt(request["prompt"])
    graph["12"]["inputs"]["noise_seed"] = request["seed"]
    graph["21"]["inputs"]["filename_prefix"] = f"video-{index:03d}"


def generate(requests):
    with TemporaryDirectory(prefix="ltx-") as tmp:
        work = Path(tmp)
        config = json.loads((HERE / "config.json").read_text())
        prepare_workspace(work, config["models"])
        inputs = work / "input"
        (inputs / "reference_beat.wav").symlink_to(HERE / config["reference_audio"])
        graph = json.loads((HERE / "workflow.json").read_text())
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                image_name = f"input-{index:03d}.png"
                with Image.open(request["image"]) as source:
                    source.convert("RGB").save(inputs / image_name)
                configure_graph(graph, index, image_name, request)
                save_clip(server, work, graph, request["output"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.image and args.prompt and args.output:
        requests = [vars(args)]
    else:
        parser.error("Provide --requests, or --image with --prompt and --output")
    generate(requests)


if __name__ == "__main__":
    main()
