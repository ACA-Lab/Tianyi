"""Generate PNG images using the CUDA stable-diffusion.cpp Ideogram 4 server."""

import base64
import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download

from tianyi.models.video_diffusion import read_requests

SERVER_URL = "http://127.0.0.1:1234"


@contextmanager
def serve(models):
    argv = ["/opt/tianyi/sd-cpp/sd-server"]
    for option, spec in models.items():
        argv.extend([f"--{option}", hf_hub_download(**spec)])
    argv.extend(
        [
            "--diffusion-fa",
            "--offload-to-cpu",
            "--listen-ip",
            "127.0.0.1",
            "--listen-port",
            "1234",
            "--log-level",
            "info",
        ]
    )
    with subprocess.Popen(argv) as server:
        try:
            deadline = time.monotonic() + 900
            while server.poll() is None:
                try:
                    with urlopen(SERVER_URL + "/v1/models", timeout=5) as response:
                        json.load(response)
                    break
                except URLError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "The Ideogram server did not finish loading its models"
                        )
                    time.sleep(2)
            else:
                raise subprocess.CalledProcessError(server.returncode, argv)
            yield
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()


def generate(request):
    options = {
        "seed": request["seed"],
        "width": 1024,
        "height": 1024,
        "sample_params": {"sample_steps": 20, "sample_method": "euler"},
    }
    prompt = (
        request["prompt"]
        + " <sd_cpp_extra_args>"
        + json.dumps(options, separators=(",", ":"))
        + "</sd_cpp_extra_args>"
    )
    body = {"prompt": prompt, "size": "1024x1024", "n": 1, "output_format": "png"}
    call = Request(
        SERVER_URL + "/v1/images/generations",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(call, timeout=3600) as response:
        encoded = json.load(response)["data"][0]["b64_json"]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(base64.b64decode(encoded, validate=True))


def main():
    requests = read_requests(__doc__)
    models = json.loads(Path(__file__).with_name("config.json").read_text())["models"]
    with serve(models):
        for request in requests:
            generate(request)


if __name__ == "__main__":
    main()
