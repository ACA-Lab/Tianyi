"""Generate a Stage 1 mesh and its rotating preview on MLU590."""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("/outputs/3dtopia"))
    args = parser.parse_args()

    set_precision()
    import sample_stage1

    rows = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [vars(args)]
    )
    weights = hf_hub_download(
        "3DTopia/3DTopia",
        "model.safetensors",
        revision="42290b4e69239a7091a6814115a3094c0b806d96",
    )
    config = Path(sample_stage1.__file__).parent / "configs/default.yaml"
    for row in rows:
        sample_stage1.main(
            [
                "--config",
                str(config),
                "--ckpt",
                weights,
                "--text",
                row["prompt"],
                "--sampler",
                "ddim",
                "--steps",
                "200",
                "--cfg_scale",
                "7.5",
                "--seed",
                str(row["seed"]),
                "--test_folder",
                str(Path(row["output"]).resolve()),
            ]
        )


if __name__ == "__main__":
    main()
