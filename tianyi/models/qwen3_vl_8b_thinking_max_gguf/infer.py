"""Caption an image with Qwen3-VL 8B Q8_0 through llama.cpp."""

import json
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.captioning import read_requests, write_caption

LLAMA = "/opt/tianyi/llama-vision/llama-mtmd-cli"


def final_caption(stdout):
    return " ".join(
        line.strip()
        for line in stdout.rsplit("</think>", 1)[-1].splitlines()
        if line.strip() not in ("", ">")
    )


def main(llama=LLAMA, *, flash_attention=None):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = {"repo_id": config["repo_id"], "revision": config["revision"]}
    model = hf_hub_download(**source, filename=config["model"])
    projector = hf_hub_download(**source, filename=config["projector"])
    attention_args = [] if flash_attention is None else ["-fa", flash_attention]
    for request in requests:
        output = subprocess.run(
            [
                llama,
                "-m",
                model,
                "--mmproj",
                projector,
                "--image",
                request["image"],
                "-p",
                request["prompt"],
                "-ngl",
                "99",
                "-c",
                str(config["context_size"]),
                "-n",
                str(config["max_tokens"]),
                "--image-min-tokens",
                str(config["image_min_tokens"]),
                "-lv",
                "3",
                *attention_args,
                "--temp",
                "0",
                "--seed",
                str(request["seed"]),
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        ).stdout
        caption = final_caption(output)
        if not caption:
            raise ValueError(f"No caption generated for {request['image']}")
        write_caption(request["output"], caption)


if __name__ == "__main__":
    main()
