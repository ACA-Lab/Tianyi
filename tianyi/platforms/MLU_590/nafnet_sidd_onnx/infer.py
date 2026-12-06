"""Denoise an RGB image with NAFNet-SIDD-width64 on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.nafnet_sidd_onnx import infer
from tianyi.platforms.MLU_590.apisr_grl_gan_x4_onnx.graph import OnnxGraph


class MluSession:
    def __init__(self, checkpoint):
        self.graph = OnnxGraph(Path(checkpoint), torch.device("mlu:0"))

    @torch.inference_mode()
    def run(self, _names, feeds):
        output = self.graph(torch.from_numpy(feeds["input"]).to(self.graph.device))
        return [output.cpu().numpy()]


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return MluSession(hf_hub_download(**config["checkpoint"]))


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
