"""Edit with DreamOmni2 using the F16 GGUF vision-language model."""

import base64
import json
import mimetypes
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import torch
from diffusers.utils import load_image
from dreamomni2.pipeline_dreamomni2 import DreamOmni2Pipeline
from huggingface_hub import snapshot_download
from utils.vprocess import resizeinput

from tianyi.models.image_to_image import read_requests
from tianyi.models.modelscope_files import download_files

SERVER = "http://127.0.0.1:8080"


def wait_until_ready(server, client):
    while server.poll() is None:
        try:
            with client.open(f"{SERVER}/health", timeout=2) as response:
                if json.load(response)["status"] == "ok":
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    raise RuntimeError(
        f"DreamOmni2 llama-server exited with status {server.returncode}"
    )


def rewrite_instruction(client, source, prompt, seed):
    media_type = mimetypes.guess_type(source.name)[0]
    image = base64.b64encode(source.read_bytes()).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{image}"},
                },
                {"type": "text", "text": prompt + " It is editing task."},
            ],
        }
    ]
    payload = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 4096,
        "seed": seed,
        "cache_prompt": False,
    }
    request = Request(
        f"{SERVER}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with client.open(request) as response:
        text = json.load(response)["choices"][0]["message"]["content"]
    # The author CLI strips the response's enclosing markers.
    return text[6:-7]


def main(*, device="cuda:0", server_devices=("--device", "CUDA1"), server_env=None):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[config["vlm"], config["projector"], config["edit_lora"]],
        )
    )
    base = json.loads(
        (Path(__file__).parents[1] / "kontext_dev" / "base.json").read_text()
    )
    base = download_files(**base)
    command = [
        "/opt/tianyi/llama-vision/llama-server",
        "--model",
        str(weights / config["vlm"]),
        "--mmproj",
        str(weights / config["projector"]),
        *server_devices,
        "--n-gpu-layers",
        "999",
        "--ctx-size",
        "32768",
        "--parallel",
        "1",
        "--threads",
        "8",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--no-webui",
    ]
    client = build_opener(ProxyHandler({}))
    with subprocess.Popen(command, env=server_env) as server:
        try:
            wait_until_ready(server, client)
            pipe = DreamOmni2Pipeline.from_pretrained(
                base, torch_dtype=torch.bfloat16, local_files_only=True
            ).to(device)
            pipe.load_lora_weights(
                str(weights), weight_name=config["edit_lora"], adapter_name="edit"
            )
            pipe.set_adapters(["edit"], adapter_weights=[1])
            for request in requests:
                source = Path(request["image"])
                prompt = rewrite_instruction(
                    client, source, request["prompt"], request["seed"]
                )
                image = resizeinput(load_image(str(source)))
                output = Path(request["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                pipe(
                    images=[image],
                    height=image.height,
                    width=image.width,
                    prompt=prompt,
                    generator=torch.Generator(device).manual_seed(request["seed"]),
                    **config["sampling"],
                ).images[0].save(output)
        finally:
            server.terminate()


if __name__ == "__main__":
    main()
