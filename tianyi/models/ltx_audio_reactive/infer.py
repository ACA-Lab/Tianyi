"""Generate audio-reactive LTX 2.3 videos with the frozen ComfyUI graph."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download
from PIL import Image

HERE = Path(__file__).resolve().parent
COMFY = Path("/opt/ComfyUI")
API = "http://127.0.0.1:8188"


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


def prepare_models(directory):
    config = json.loads((HERE / "config.json").read_text())
    for spec in config["models"]:
        source = hf_hub_download(
            spec["repo_id"], spec["filename"], revision=spec["revision"]
        )
        folder = directory / spec["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / Path(spec["filename"]).name).symlink_to(source)
    return config


def api(path, payload=None):
    request = Request(API + path)
    if payload is not None:
        request.add_header("Content-Type", "application/json")
        request.data = json.dumps(payload).encode()
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


@contextmanager
def comfy_server(work):
    args = [
        sys.executable,
        COMFY / "main.py",
        "--disable-auto-launch",
        "--disable-api-nodes",
        "--listen",
        "127.0.0.1",
        "--port",
        "8188",
        "--user-directory",
        work / "user",
        "--input-directory",
        work / "input",
        "--output-directory",
        work / "output",
        "--temp-directory",
        work / "temp",
        "--extra-model-paths-config",
        work / "paths.yaml",
        "--reserve-vram",
        "12",
        "--disable-cuda-malloc",
        "--disable-smart-memory",
        "--cpu-vae",
        "--async-offload",
        "1",
    ]
    with subprocess.Popen(args, cwd=COMFY) as server:
        try:
            while True:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"ComfyUI exited with status {server.returncode}"
                    )
                try:
                    api("/system_stats")
                except URLError:
                    time.sleep(1)
                else:
                    break
            yield server
        finally:
            server.terminate()


def configure_graph(graph, index, image_name, request):
    graph["30"]["inputs"]["image"] = image_name
    graph["5"]["inputs"]["text"] = audio_prompt(request["prompt"])
    graph["12"]["inputs"]["noise_seed"] = request["seed"]
    graph["21"]["inputs"]["filename_prefix"] = f"video-{index:03d}"


def generate(requests):
    with TemporaryDirectory(prefix="ltx-") as tmp:
        work = Path(tmp)
        config = prepare_models(work / "models")
        inputs = work / "input"
        inputs.mkdir()
        for folder in ("output", "user", "temp"):
            (work / folder).mkdir()
        (inputs / "reference_beat.wav").symlink_to(HERE / config["reference_audio"])
        paths = {
            "tianyi": {
                "base_path": str(work / "models"),
                "checkpoints": "checkpoints",
                "loras": "loras",
                "text_encoders": "text_encoders",
            }
        }
        (work / "paths.yaml").write_text(json.dumps(paths))
        graph = json.loads((HERE / "workflow.json").read_text())
        with comfy_server(work) as server:
            for index, request in enumerate(requests):
                image_name = f"input-{index:03d}.png"
                with Image.open(request["image"]) as source:
                    source.convert("RGB").save(inputs / image_name)
                configure_graph(graph, index, image_name, request)
                identity = api("/prompt", {"prompt": graph})["prompt_id"]
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(
                            f"ComfyUI exited with status {server.returncode}"
                        )
                    history = api(f"/history/{identity}")
                    if identity in history:
                        break
                    time.sleep(1)
                result = history[identity]
                if result["status"]["status_str"] != "success":
                    raise RuntimeError(json.dumps(result["status"]))
                video = result["outputs"]["21"]["images"][0]
                dest = Path(request["output"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(
                    work / "output" / video["subfolder"] / video["filename"], dest
                )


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
