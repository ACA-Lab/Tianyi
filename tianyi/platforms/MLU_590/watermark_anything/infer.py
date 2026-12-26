"""Embed a Watermark Anything message on MLU590."""

import hashlib
import json
from pathlib import Path

import torch
import torch_mlu
from huggingface_hub import hf_hub_download
from notebooks import inference_utils
from watermark_anything.data.metrics import msg_predict_inference

from tianyi.models.watermark_anything.infer import (  # noqa: F401
    embed,
    image_tensor,
    main,
    to_rgb,
)
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/watermark_anything/config.json"
CHECKPOINT_SHA256 = "90ef232384e023bd63245eb0c131abd69d2afc7b8f17a71ccedceb542bf009e2"


def load_model(device):
    set_precision()
    torch_mlu._MLUC._set_cnnl_benchmark(False)
    checkpoint = json.loads(CONFIG.read_text())["checkpoint"]
    weights = Path(hf_hub_download(**checkpoint))
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Watermark Anything checkpoint hash changed")
    params = (
        Path(inference_utils.__file__).resolve().parents[1] / "checkpoints/params.json"
    )
    model = inference_utils.load_model_from_checkpoint(params, weights)
    if model.attenuation is None:
        raise ValueError("The checkpoint requires its JND attenuation model")
    return model.to(device).eval()


def recover(model, image):
    with torch.inference_mode():
        preds = model.detect(image)["preds"]
    # The official masked bit average uses FP64.
    decoded = msg_predict_inference(preds[:, 1:].cpu(), preds[:, :1].sigmoid().cpu())
    return decoded[0].int().tolist()


if __name__ == "__main__":
    main(device="mlu:0", load=load_model, description=__doc__)
