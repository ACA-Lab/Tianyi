"""Transfer hair shape and color from separate photos on MLU590."""

import argparse
import json
import os
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

SOURCE = Path("/opt/tianyi/hairfastgan")
EXTRA_WEIGHTS = [
    "FeatureStyleEncoder/143_enc.pth",
    "FeatureStyleEncoder/79999_iter.pth",
    "FeatureStyleEncoder/backbone.pth",
    "FeatureStyleEncoder/psp_ffhq_encode.pt",
    "sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--requests", type=Path)
    inputs.add_argument("--face", type=Path)
    parser.add_argument("--shape", type=Path)
    parser.add_argument("--color", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        rows = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.shape and args.color and args.output:
        rows = [
            {
                "image": [args.face, args.shape, args.color],
                "seed": args.seed,
                "output": args.output,
            }
        ]
    else:
        parser.error("--face requires --shape, --color and --output")
    for row in rows:
        row["image"] = [Path(path).resolve() for path in row["image"]]
        row["output"] = Path(row["output"]).resolve()

    os.environ.pop("TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE", None)
    warnings.filterwarnings(
        "error",
        message=r".*(?:not currently supported on the MLU backend|fallback to run on CPU|fall back to CPU).*",
    )
    import torch
    import torch_mlu  # noqa: F401
    from huggingface_hub import snapshot_download
    from torchvision.utils import save_image

    from tianyi.models.hairfastgan.infer import REPO, REVISION, WEIGHT_FILES

    torch.mlu.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.cnnl.deterministic = True

    weights = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            allow_patterns=[
                *WEIGHT_FILES,
                *(f"pretrained_models/{name}" for name in EXTRA_WEIGHTS),
            ],
        )
    )
    load = torch.load

    def load_checkpoint(path, *args, **kwargs):
        kwargs.setdefault("map_location", "cpu")
        # The pinned author checkpoints include legacy checkpoint objects.
        kwargs.setdefault("weights_only", False)
        return load(path, *args, **kwargs)

    previous = Path.cwd()
    with TemporaryDirectory(prefix="hairfastgan-") as directory:
        work = Path(directory)
        (work / "models").symlink_to(SOURCE / "models", target_is_directory=True)
        (work / "pretrained_models").symlink_to(
            weights / "pretrained_models", target_is_directory=True
        )
        os.chdir(work)
        try:
            from hair_swap import HairFast, get_parser

            options = get_parser().parse_args([])
            options.device = "mlu:0"
            with patch.object(torch, "load", load_checkpoint):
                model = HairFast(options)
                for row in rows:
                    image = model.swap(
                        *row["image"],
                        seed=row["seed"],
                        align=not row.get("aligned", False),
                    )
                    row["output"].parent.mkdir(parents=True, exist_ok=True)
                    save_image(image, row["output"])
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
