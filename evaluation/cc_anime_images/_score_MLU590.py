"""Extract TorchMetrics Inception features on MLU590 and score them on CPU."""

import json
from hashlib import file_digest
from pathlib import Path

import torch
import torch_mlu
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance

from evaluation.cc_anime_images.evaluate import REVISION, inputs
from evaluation.torchmetrics_fid_kid import INCEPTION, cache_inception

INCEPTION_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


class CpuFeatures(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images).to(device="cpu", dtype=torch.float32)


@torch.inference_mode()
def main():
    output = Path("/outputs")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch_mlu.backends.cnnl.set_flags(_allow_tf32=True, _fp32_precision=None)
    cache_inception()
    with (Path(torch.hub.get_dir()) / "checkpoints" / INCEPTION).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != INCEPTION_SHA256:
            raise ValueError("Inception SHA-256 differs from the pinned checkpoint")

    fid = FrechetInceptionDistance(feature=2048, normalize=False)
    kid = KernelInceptionDistance(
        subsets=100, subset_size=50, feature=2048, normalize=False
    )
    device = torch.device("mlu:0")
    fid.inception = CpuFeatures(fid.inception.to(device).eval())
    kid.inception.to(device).eval()
    reference, generated = inputs(output / "generated")
    for images, real in ((reference, True), (generated, False)):
        for batch in images.split(16):
            batch = batch.to(device)
            fid.update(batch, real=real)
            kid.update(batch, real=real)
    kid.real_features = [features.cpu() for features in kid.real_features]
    kid.fake_features = [features.cpu() for features in kid.fake_features]
    fid_score = fid.compute()
    kid_mean, kid_std = kid.compute()
    result = {
        "dataset_revision": REVISION,
        "generated_count": len(generated),
        "reference_count": len(reference),
        "fid": float(fid_score),
        "kid": float(kid_mean),
        "kid_std": float(kid_std),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
