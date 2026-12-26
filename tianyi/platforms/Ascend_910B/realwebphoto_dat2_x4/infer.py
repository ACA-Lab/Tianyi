import numpy as np
import torch
from PIL import Image

from tianyi.models.realwebphoto_dat2_x4.infer import download_model
from tianyi.models.sr_cli import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.realwebphoto_dat2_x4.graph import Graph


def load_model():
    use_fp32()
    return Graph(download_model(), "npu:0")


@torch.inference_mode()
def upscale(model, image):
    rgb = torch.from_numpy(np.asarray(image.convert("RGB")).copy())
    x = rgb.permute(2, 0, 1)[None].float().div_(255).contiguous().to("npu:0")
    pixels = model(x)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale)
