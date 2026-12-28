"""Predict a Gaussian PLY with Apple SHARP on Ascend 910B."""

from unittest.mock import patch

import torch
import torch.nn.functional as F
from sharp.utils.gaussians import unproject_gaussians

from tianyi.models.apple_sharp.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.gelu import gelu


@torch.inference_mode()
def predict(model, pixels, focal):
    height, width = pixels.shape[:2]
    device = next(model.parameters()).device
    image = torch.from_numpy(pixels.copy()).float().to(device).permute(2, 0, 1) / 255
    disparity = torch.tensor([focal / width], dtype=torch.float32).to(device)
    size = (1536, 1536)
    resized = F.interpolate(image[None], size, mode="bilinear", align_corners=True)
    with patch.object(F, "gelu", gelu):
        gaussians = model(resized, disparity)

    # Unprojection decomposes the covariances with a CPU SVD.
    intrinsics = torch.tensor(
        [
            [focal, 0, width / 2, 0],
            [0, focal, height / 2, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )
    intrinsics[0] *= size[0] / width
    intrinsics[1] *= size[1] / height
    return unproject_gaussians(gaussians.to("cpu"), torch.eye(4), intrinsics, size)


def configure():
    use_fp32()
    torch.set_num_threads(4)
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    return torch.device("npu:0")


if __name__ == "__main__":
    main(device=configure(), predict_image=predict)
