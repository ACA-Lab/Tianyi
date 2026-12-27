from unittest.mock import patch

import torch
from segment_anything import automatic_mask_generator
from torchvision.ops import batched_nms

from evaluation.coco_sam_segmentation._benchmark import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def cpu_nms(boxes, scores, idxs, iou_threshold):
    keep = batched_nms(boxes.cpu(), scores.cpu(), idxs.cpu(), iou_threshold)
    return keep.to(boxes.device)


if __name__ == "__main__":
    use_fp32()
    with (
        torch.inference_mode(),
        patch.object(automatic_mask_generator, "batched_nms", cpu_nms),
    ):
        main(device="npu:0")
