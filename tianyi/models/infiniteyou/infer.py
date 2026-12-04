"""Generate identity-conditioned portraits with InfiniteYou FLUX AES Stage 2."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image
from pipelines.pipeline_infu_flux import InfUFluxPipeline

from tianyi.models.facexlib_weights import arcface_weights
from tianyi.models.modelscope_files import download_files

REFERENCE = Path("/opt/tianyi/infiniteyou/assets/examples/man.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--image", type=Path, default=REFERENCE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests is None:
        if args.output is None:
            parser.error("--prompt requires --output")
        requests = [vars(args)]
    else:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = download_files(**config["base"])
    model = Path(snapshot_download(**config["model"]))
    pipe = InfUFluxPipeline(
        base_model_path=str(base),
        infu_model_path=str(model / "infu_flux_v1.0/aes_stage2"),
        insightface_root_path=str(model / "supports/insightface"),
        cpu_offload=True,
        arcface_model_root=str(arcface_weights().parent),
    )
    for request in requests:
        with Image.open(request.get("image", args.image)) as reference:
            image = pipe(
                id_image=reference.convert("RGB"),
                prompt=request["prompt"],
                seed=request["seed"],
                cpu_offload=True,
                **config["sampling"],
            )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
