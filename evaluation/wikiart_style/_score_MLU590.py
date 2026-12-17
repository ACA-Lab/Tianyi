"""Run WikiArt Inception and KID on MLU590 with FP64 FID statistics on CPU."""

import torch
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance

from evaluation.wikiart_style._score import main
from tianyi.platforms.MLU_590.precision import set_precision


@torch.inference_mode()
def score(reference, generated):
    fid = FrechetInceptionDistance(feature=2048, normalize=False)
    fid.inception.to("mlu:0").eval()
    # TorchMetrics accumulates FID covariance in FP64 on the host.
    fid.inception.register_forward_hook(lambda module, args, output: output.cpu())
    kid = KernelInceptionDistance(
        subsets=100, subset_size=50, feature=2048, normalize=False
    )
    kid.inception.to("mlu:0").eval()
    for metric in (fid, kid):
        for images, real in ((reference, True), (generated, False)):
            for batch in images.split(16):
                metric.update(batch.to("mlu:0"), real=real)
    value = fid.compute()
    mean, std = kid.compute()
    return {"fid": float(value), "kid": float(mean), "kid_std": float(std)}


if __name__ == "__main__":
    set_precision()
    main(score)
