"""Transfer hairstyle shape and hair color using three reference images."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from torchvision.utils import save_image

SOURCE = Path("/opt/tianyi/hairfastgan")
REPO = "AIRI-Institute/HairFastGAN"
REVISION = "47855f8ea72b02294649385211a1ae1fd7dcb58e"
LANDMARKS = "pretrained_models/ShapeAdaptor/shape_predictor_68_face_landmarks.dat"
WEIGHT_FILES = [
    LANDMARKS,
    "pretrained_models/StyleGAN/ffhq.pt",
    "pretrained_models/StyleGAN/ffhq_PCA.npz",
    "pretrained_models/Rotate/rotate_best.pth",
    "pretrained_models/Blending/checkpoint.pth",
    "pretrained_models/PostProcess/pp_model.pth",
    "pretrained_models/PostProcess/latent_avg.pt",
    "pretrained_models/ArcFace/backbone_ir50.pth",
    "pretrained_models/ShapeAdaptor/mask_generator.pth",
    "pretrained_models/BiSeNet/face_parsing_79999_iter.pth",
    "pretrained_models/encoder4editing/e4e_ffhq_encode.pt",
    "pretrained_models/FeatureStyleEncoder/143_enc.pth",
    "pretrained_models/FeatureStyleEncoder/79999_iter.pth",
    "pretrained_models/FeatureStyleEncoder/backbone.pth",
    "pretrained_models/FeatureStyleEncoder/psp_ffhq_encode.pt",
    "pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth",
]


def main(*, device="cuda"):
    from hair_swap import HairFast, get_parser

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.requests.read_text().splitlines()]
    for row in rows:
        row["image"] = [Path(path).resolve() for path in row["image"]]
        row["output"] = Path(row["output"]).resolve()
    weights = Path(
        snapshot_download(REPO, revision=REVISION, allow_patterns=WEIGHT_FILES)
    )
    options = get_parser().parse_args([])
    options.device = device
    previous = Path.cwd()
    with TemporaryDirectory() as name:
        work = Path(name)
        (work / "models").symlink_to(SOURCE / "models", target_is_directory=True)
        (work / "pretrained_models").symlink_to(
            weights / "pretrained_models", target_is_directory=True
        )
        os.chdir(work)
        try:
            model = HairFast(options)
            for row in rows:
                image = model.swap(
                    *row["image"], seed=row["seed"], align=not row.get("aligned", False)
                )
                if isinstance(image, tuple):
                    image = image[0]
                row["output"].parent.mkdir(parents=True, exist_ok=True)
                save_image(image, str(row["output"]))
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
