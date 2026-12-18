"""Score the Isotropic3D turntable using the archived Inception-v3 KID proxy."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

FRAME_INDICES = (0, 17, 34, 51, 68, 85, 102, 119)
TRANSFORM = Compose(
    [
        Resize(299),
        CenterCrop(299),
        ToTensor(),
        Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def read_turntable(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        for index in range(120):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Expected 120 frames in {path}; stopped at {index}")
            if index in FRAME_INDICES:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if capture.read()[0]:
            raise ValueError(f"Expected 120 frames in {path}")
    finally:
        capture.release()
    return frames


@torch.inference_mode()
def features(model, images):
    device = next(model.parameters()).device
    return np.stack(
        [
            model(TRANSFORM(image).unsqueeze(0).to(device))
            .flatten(1)
            .float()
            .cpu()
            .numpy()[0]
            for image in images
        ]
    )


def kernel(first, second):
    return (first @ second.T / first.shape[1] + 1.0) ** 3


def off_diagonal_mean(matrix):
    count = len(matrix)
    return (matrix.sum() - np.trace(matrix)) / (count * (count - 1))


def main(device="cuda"):
    output = Path("/outputs")
    generated = read_turntable(output / "generated/turntable.mp4")
    with (
        Image.open(output / "fixture/target_02.png") as first,
        Image.open(output / "fixture/target_03.png") as second,
    ):
        reference = [first.convert("RGB"), second.convert("RGB")]
    weights = torch.hub.load_state_dict_from_url(
        Inception_V3_Weights.IMAGENET1K_V1.url, progress=True, check_hash=True
    )
    model = inception_v3(
        weights=None, aux_logits=False, transform_input=False, init_weights=False
    )
    model.load_state_dict(
        {
            key: value
            for key, value in weights.items()
            if not key.startswith("AuxLogits.")
        }
    )
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    real = features(model, reference)
    fake = features(model, generated)
    kid = (
        off_diagonal_mean(kernel(real, real))
        + off_diagonal_mean(kernel(fake, fake))
        - 2 * kernel(real, fake).mean()
    )
    result = {
        "kid_proxy": float(kid),
        "generated_count": len(fake),
        "reference_count": len(real),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
