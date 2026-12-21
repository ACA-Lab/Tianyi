"""SAM NMS: same-category greedy IoU suppression on MLU."""

import torch
from torchvision.ops.boxes import batched_nms as cpu_batched_nms


def batched_nms_mlu(boxes, scores, idxs, iou_threshold):
    # SAM also invokes NMS on CPU after its original OpenCV postprocessing.
    if boxes.device.type == "cpu":
        return cpu_batched_nms(boxes, scores, idxs, iou_threshold)
    if boxes.device.type != "mlu":
        raise ValueError("expected MLU or original CPU postprocessing")
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    if boxes.shape[0] >= 2**31:
        raise OverflowError("NMS indices exceed MLU int32 range")
    order = torch.argsort(scores, descending=True, stable=True)
    kept = torch.empty(order.shape, dtype=torch.int32, device=boxes.device)
    count = 0
    while order.numel():
        current = order[0]
        kept[count] = current
        count += 1
        rest = order[1:]
        if rest.numel() == 0:
            break
        a, b = boxes[current], boxes[rest]
        lt = torch.maximum(a[:2], b[:, :2])
        rb = torch.minimum(a[2:], b[:, 2:])
        wh = (rb - lt).clamp_min(0)
        inter = wh[:, 0] * wh[:, 1]
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area_a + area_b - inter)
        order = rest[~((idxs[rest] == idxs[current]) & (iou > iou_threshold))]
    return kept[:count].to(torch.long)
