"""Run the learned COCO condition detectors on MLU590."""

import sys

from tianyi.platforms.MLU_590.controlnet import configure

from ._benchmark import ConditionImage, canny, run
from .learned_lines import load_cropped_lineart, load_method

CHECK_OUTPUT_CONTRAST = {
    "controlnet_sd15_seg_coco25",
    "sd_controlnet_seg_coco25",
    "sd_controlnet_canny_coco25",
    "sd_controlnet_depth_coco25",
    "sd_controlnet_hed_coco25",
    "sd_controlnet_mlsd_coco25",
    "sd_controlnet_normal_coco25",
    "sd_controlnet_scribble_coco25",
    "t2i_adapter_lineart_sdxl",
}


def load_protocol(name):
    if name == "lineart_384":
        from tianyi.platforms.MLU_590.precision import set_precision

        set_precision()
        return ConditionImage(load_cropped_lineart(device="mlu:0"))
    if name == "canny":
        return ConditionImage(canny)
    if name == "depth":
        configure()
        from .depth import RelativeDepth

        return RelativeDepth(device="mlu:0", use_fast=False)
    if name == "dexined":
        configure()
        from .dexined import DexiNedEdges

        return ConditionImage(DexiNedEdges(device="mlu:0"))
    if name == "dpt_normals":
        configure()
        from .dpt_normals import DptNormals

        return ConditionImage(DptNormals(device="mlu:0", use_fast=False))
    if name == "segmentation":
        from tianyi.platforms.MLU_590.precision import set_precision

        from .segmentation import SemanticSegmentation

        set_precision()
        return SemanticSegmentation(device="mlu:0", use_fast=False)

    import torch_mlu  # noqa: F401

    return ConditionImage(load_method(name, device="mlu:0"))


if __name__ == "__main__":
    mode, model = sys.argv[1:]
    if model in {
        "sd_controlnet_hed_coco25",
        "controlnet_sd15_mlsd_coco25",
        "sd_controlnet_mlsd_coco25",
        "sd_controlnet_scribble_coco25",
    }:
        configure()
    run(
        mode,
        model,
        protocol_loader=load_protocol,
        min_output_std=5 if model in CHECK_OUTPUT_CONTRAST else None,
    )
