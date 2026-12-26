import torch

from tianyi.models.apisr_grl_gan_x4_onnx.infer import (
    download_model,
    model_input,
    output_image,
)
from tianyi.models.sr_cli import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.realwebphoto_dat2_x4.graph import Graph


def load_model():
    use_fp32()
    return Graph(download_model(), "npu:0")


@torch.inference_mode()
def upscale(model, image):
    patch = torch.from_numpy(model_input(image)).to("npu:0")
    return output_image(model(patch).cpu().numpy())


if __name__ == "__main__":
    main(load_model, upscale)
