"""Run video workflows through the ComfyUI server in the A100 image."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps, ImageSequence

COMFY = Path(os.environ.get("TIANYI_COMFY_ROOT", "/opt/ComfyUI"))
API = "http://127.0.0.1:8188"


def download_weight(spec):
    if "modelscope_revision" in spec:
        from tianyi.models.modelscope_files import download_files

        folder = download_files(
            spec["repo_id"],
            spec["modelscope_revision"],
            {spec["filename"]: spec["sha256"]},
        )
        return folder / spec["filename"]
    return hf_hub_download(
        spec["repo_id"],
        spec["filename"],
        revision=spec["revision"],
        repo_type=spec.get("repo_type"),
    )


def prepare_workspace(work, models, resolve=download_weight, *, custom_nodes=None):
    for folder in ("input", "output", "user", "temp"):
        (work / folder).mkdir()
    folders = {spec["folder"]: spec["folder"] for spec in models}
    if custom_nodes:
        roots = [custom_nodes] if isinstance(custom_nodes, str) else custom_nodes
        folders["custom_nodes"] = "\n".join(
            str(Path(__file__).resolve().parent / root) for root in roots
        )
    paths = {"tianyi": {"base_path": str(work / "models"), **folders}}
    (work / "paths.yaml").write_text(json.dumps(paths))
    for spec in models:
        source = resolve(spec)
        folder = work / "models" / spec["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / Path(spec["filename"]).name).symlink_to(source)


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
def comfy_server(work, args, *, legacy=False, server_module=None):
    entry = ["-m", server_module] if server_module else [COMFY / "main.py"]
    command = [
        sys.executable,
        *entry,
        "--disable-auto-launch",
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
    ]
    if not legacy:
        command.extend(
            (
                "--disable-api-nodes",
                "--database-url",
                f"sqlite:///{work}/user/comfyui.db",
            )
        )
    command.extend(args)
    with subprocess.Popen(command, cwd=COMFY) as server:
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


def run_graph(server, graph):
    identity = api("/prompt", {"prompt": graph})["prompt_id"]
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with status {server.returncode}")
        history = api(f"/history/{identity}")
        if identity in history:
            break
        time.sleep(1)
    result = history[identity]
    if result["status"]["status_str"] != "success":
        raise RuntimeError(json.dumps(result["status"]))
    return result["outputs"]


def encode_ffv1(files, output, *, fps=8, ffmpeg="ffmpeg"):
    with Image.open(files[0]) as clip:
        frames = b"".join(
            frame.convert("RGB").tobytes() for frame in ImageSequence.Iterator(clip)
        )
        command = [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{clip.width}x{clip.height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-g",
            "1",
            "-pix_fmt",
            "bgr0",
            "-f",
            "matroska",
            str(output),
        ]
        subprocess.run(command, input=frames, check=True)


def save_output(
    server, work, graph, output, save_node="21", output_key="images", encode=None
):
    entries = run_graph(server, graph)[save_node][output_key]
    files = [work / "output" / item["subfolder"] / item["filename"] for item in entries]
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if encode:
        encode(files, dest)
    else:
        shutil.copyfile(files[0], dest)


def run_png_guided_workflow(
    model_dir, requests, filename_prefix, prepare_server=None, *, server_module=None
):
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx-guide-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        if prepare_server is not None:
            prepare_server(work, config)
        with comfy_server(
            work, config["server_args"], server_module=server_module
        ) as server:
            for index, request in enumerate(requests):
                guide = f"guides-{index:03d}"
                shutil.copytree(request["guides"], work / "input" / guide)
                graph["24"]["inputs"]["folder"] = guide
                graph["5"]["inputs"]["text"] = request["prompt"]
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = (
                    f"{filename_prefix}-{index:03d}"
                )
                save_output(server, work, graph, request["output"], save_node="21")


def text_requests(description):
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --output")
    return requests


def run_text_workflow(
    model_dir,
    prompt_node,
    description,
    prepare_adapter=None,
    *,
    load_workflow=None,
    seed_nodes=("12",),
    seed_field="noise_seed",
    save_node="21",
    output_key="images",
    output_prefix="video",
    prompt_key="text",
    format_prompt=str,
    encode=None,
    resolve=download_weight,
    server_args=None,
    extra_server_args=(),
    server_module=None,
):
    requests = text_requests(description)

    config = json.loads((model_dir / "config.json").read_text())
    if load_workflow:
        config, graph = load_workflow(config)
    else:
        graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx-") as tmp:
        work = Path(tmp)
        prepare_workspace(
            work, config["models"], resolve, custom_nodes=config.get("custom_nodes")
        )
        if prepare_adapter:
            prepare_adapter(work, config)
        args = config["server_args"] if server_args is None else server_args
        with comfy_server(
            work,
            [*args, *extra_server_args],
            server_module=server_module,
            legacy=config.get("legacy_server", False),
        ) as server:
            for index, request in enumerate(requests):
                graph[prompt_node]["inputs"][prompt_key] = config.get(
                    "prompt_prefix", ""
                ) + format_prompt(request["prompt"])
                for node in seed_nodes:
                    graph[node]["inputs"][seed_field] = request["seed"]
                graph[save_node]["inputs"]["filename_prefix"] = (
                    f"{output_prefix}-{index:03d}"
                )
                save_output(
                    server,
                    work,
                    graph,
                    request["output"],
                    save_node,
                    output_key=output_key,
                    encode=encode,
                )


run_text_to_video = run_text_workflow


def image_requests(description, *, with_control=False, image_count=None):
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--requests", type=Path)
    group.add_argument("--image", type=Path, nargs=image_count)
    parser.add_argument("--prompt")
    if with_control:
        parser.add_argument("--control", type=Path, help="Driving video")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if with_control and not args.requests and not args.control:
        parser.error("--image requires --control for this model")
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.prompt and args.output:
        requests = [vars(args)]
    else:
        parser.error("--image requires --prompt and --output")
    return requests


def run_image_workflow(
    model_dir,
    description,
    *,
    image_node,
    load_workflow=None,
    prompt_node,
    control_node=None,
    format_prompt=str,
    center_crop=None,
    prepare_image=None,
    prepare_video=None,
    prepare_adapter=None,
    configure_input=None,
    copy_input=False,
    resolve=download_weight,
    prompt_key="text",
    seed_field="noise_seed",
    seed_nodes=("12",),
    save_node="21",
    output_key="images",
    encode=None,
    server_args=None,
    extra_server_args=(),
    server_module=None,
    restart_server=False,
):
    nodes = (image_node,) if isinstance(image_node, str) else image_node
    requests = image_requests(
        description,
        with_control=control_node is not None,
        image_count=len(nodes) if len(nodes) > 1 else None,
    )
    config = json.loads((model_dir / "config.json").read_text())
    if load_workflow:
        config, graph = load_workflow(config)
    else:
        graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx-") as tmp:
        work = Path(tmp)
        prepare_workspace(
            work,
            config["models"],
            resolve=resolve,
            custom_nodes=config.get("custom_nodes"),
        )
        if audio := config.get("reference_audio"):
            with urlopen(audio["url"], timeout=30) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != audio["sha256"]:
                raise ValueError(
                    f"Unexpected reference audio contents for {audio['filename']}"
                )
            (work / "input" / audio["filename"]).write_bytes(data)
        if prepare_adapter:
            prepare_adapter(work, config)
        args = config["server_args"] if server_args is None else server_args
        with ExitStack() as process:
            for i, request in enumerate(requests):
                if i == 0 or restart_server:
                    process.close()
                    server = process.enter_context(
                        comfy_server(
                            work,
                            [*args, *extra_server_args],
                            server_module=server_module,
                            legacy=config.get("legacy_server", False),
                        )
                    )
                if configure_input:
                    configure_input(graph, request)
                paths = request["image"] if len(nodes) > 1 else [request["image"]]
                for index, (node, source_path) in enumerate(
                    zip(nodes, paths, strict=True)
                ):
                    stem = (
                        f"input-{i:03d}"
                        if len(nodes) == 1
                        else f"input-{i:03d}-{index}"
                    )
                    if prepare_video:
                        name = f"{stem}.mp4"
                        prepare_video(source_path, work / "input" / name)
                    elif copy_input:
                        source = Path(source_path)
                        name = f"{stem}{source.suffix}"
                        shutil.copyfile(source, work / "input" / name)
                    else:
                        name = f"{stem}.png"
                        with Image.open(source_path) as image:
                            image = image.convert("RGB")
                            if center_crop:
                                image = ImageOps.fit(
                                    image, center_crop, method=Image.Resampling.LANCZOS
                                )
                            if prepare_image:
                                image = prepare_image(image, request)
                            image.save(work / "input" / name)
                    graph[node]["inputs"]["file" if prepare_video else "image"] = name
                if control_node:
                    control = Path(request["control"])
                    control_name = f"control-{i:03d}{control.suffix}"
                    shutil.copyfile(control, work / "input" / control_name)
                    graph[control_node]["inputs"]["file"] = control_name
                graph[prompt_node]["inputs"][prompt_key] = config.get(
                    "prompt_prefix", ""
                ) + format_prompt(request["prompt"])
                for node in seed_nodes:
                    graph[node]["inputs"][seed_field] = request["seed"] + config.get(
                        "seed_offsets", {}
                    ).get(node, 0)
                graph[save_node]["inputs"]["filename_prefix"] = f"video-{i:03d}"
                save_output(
                    server,
                    work,
                    graph,
                    request["output"],
                    save_node,
                    output_key,
                    encode,
                )


run_image_to_video = run_image_workflow
