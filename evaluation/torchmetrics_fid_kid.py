"""TorchMetrics FID and KID on byte-valued Inception inputs."""

import shutil
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance

INCEPTION = "weights-inception-2015-12-05-6726825d.pth"


def image_tensor(image, resample):
    rgb = image.convert("RGB").resize((299, 299), resample)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1)


def cache_inception():
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / INCEPTION
    if not checkpoint.exists():
        source = hf_hub_download(
            repo_id="FoundationVision/unitok_external",
            revision="256d2a00d1692acd7d45827a4d32a1607b00eac0",
            filename=INCEPTION,
        )
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, checkpoint)


def score(reference, generated, *, device="cuda"):
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    kid = KernelInceptionDistance(
        subsets=100, subset_size=50, feature=2048, normalize=False
    ).to(device)
    for images, real in ((reference, True), (generated, False)):
        for batch in images.split(16):
            batch = batch.to(device)
            fid.update(batch, real=real)
            kid.update(batch, real=real)
    fid_score = fid.compute()
    kid_mean, kid_std = kid.compute()
    return {"fid": float(fid_score), "kid": float(kid_mean), "kid_std": float(kid_std)}
