"""Transfer a reference person's appearance to a source pose with Leffa."""

from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from leffa.inference import LeffaInference
from leffa.model import LeffaModel
from leffa.transform import LeffaTransform
from leffa_utils.densepose_predictor import DensePosePredictor
from leffa_utils.utils import resize_and_center
from PIL import Image

from tianyi.models.image_to_image import run_cli

SIZE = (768, 1024)


def load_pipeline(config, **inference_options):
    weights = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[
                "pose_transfer.pth",
                "stable-diffusion-xl-1.0-inpainting-0.1/**/*.json",
                "densepose/*.yaml",
                "densepose/model_final_162be9.pkl",
            ],
        )
    )
    pose = DensePosePredictor(
        config_path=str(weights / "densepose/densepose_rcnn_R_50_FPN_s1x.yaml"),
        weights_path=str(weights / "densepose/model_final_162be9.pkl"),
    )
    model = LeffaModel(
        pretrained_model_name_or_path=str(
            weights / "stable-diffusion-xl-1.0-inpainting-0.1"
        ),
        pretrained_model=str(weights / "pose_transfer.pth"),
        dtype="float16",
    )
    return LeffaInference(model=model, **inference_options), LeffaTransform(), pose


def edit(components, request, sampling):
    inference, transform, pose = components
    pose_path, appearance_path = request["image"]
    with Image.open(pose_path) as image:
        source = resize_and_center(image.convert("RGB"), *SIZE)
    with Image.open(appearance_path) as image:
        reference = resize_and_center(image.convert("RGB"), *SIZE)
    densepose = Image.fromarray(pose.predict_iuv(np.array(source)))
    data = transform(
        {
            "src_image": [source],
            "ref_image": [reference],
            "mask": [Image.new("RGB", SIZE, "white")],
            "densepose": [densepose],
        }
    )
    result = inference(data, seed=request["seed"], **sampling)["generated_image"][0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
        prompt_required=False,
    )
