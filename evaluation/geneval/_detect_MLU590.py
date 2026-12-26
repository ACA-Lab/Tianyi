"""Move MMDetection's batched image tensors to the MLU detector."""

import torch
from mmcv.parallel import collate
from mmdet.datasets import replace_ImageToTensor
from mmdet.datasets.pipelines import Compose


def inference_detector(model, filename):
    device = next(model.parameters()).device
    pipeline = Compose(replace_ImageToTensor(model.cfg.data.test.pipeline))
    sample = pipeline({"img_info": {"filename": filename}, "img_prefix": None})
    batch = collate([sample], samples_per_gpu=1)
    # MMDetection 2.x only scatters image tensors when the device is CUDA.
    images = [image.data[0].to(device) for image in batch["img"]]
    metadata = [item.data[0] for item in batch["img_metas"]]
    with torch.no_grad():
        return model(return_loss=False, rescale=True, img=images, img_metas=metadata)[0]
