"""Compare 1,000 class-matched images using ImageNet Inception pool features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.linalg import sqrtm
from torchvision.models import Inception_V3_Weights, inception_v3

from evaluation.imagenet_reference import prepare_references


@torch.inference_mode()
def features(paths, model, device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    vectors = []
    for start in range(0, len(paths), 32):
        tensors = []
        for path in paths[start : start + 32]:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((299, 299), Image.Resampling.BILINEAR)
                pixels = np.asarray(rgb, dtype=np.float32) / 255
            tensors.append(torch.from_numpy(pixels).permute(2, 0, 1))
        batch = (torch.stack(tensors).to(device) - mean) / std
        vectors.append(model(batch).float().cpu().numpy())
    return np.concatenate(vectors)


def score(fake, real):
    delta = fake.mean(0) - real.mean(0)
    cov_fake = np.cov(fake, rowvar=False)
    cov_real = np.cov(real, rowvar=False)
    identity = np.eye(fake.shape[1])
    cov_fake += 1e-6 * identity
    cov_real += 1e-6 * identity
    root = sqrtm(cov_fake @ cov_real)
    if not np.isfinite(root).all():
        root = sqrtm((cov_fake + 1e-4 * identity) @ (cov_real + 1e-4 * identity))
    if np.max(np.abs(root.imag)) > 1e-3:
        raise ValueError("ImageNet FID covariance square root has a complex component")
    fid = delta @ delta + np.trace(cov_fake + cov_real - 2 * root.real)

    gamma = 1.0 / fake.shape[1]
    ff = (gamma * fake @ fake.T + 1) ** 3
    rr = (gamma * real @ real.T + 1) ** 3
    fr = (gamma * fake @ real.T + 1) ** 3
    kid = (
        (ff.sum() - np.trace(ff)) / (len(fake) * (len(fake) - 1))
        + (rr.sum() - np.trace(rr)) / (len(real) * (len(real) - 1))
        - 2 * fr.mean()
    )
    return {"fid": float(fid), "kid": float(kid)}


def main(device="cuda"):
    if device == "mlu":
        import torch_mlu  # noqa: F401

        torch.set_float32_matmul_precision("highest")
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = True
        torch.backends.mlu.custom.allow_tf32 = False
    output = Path("/outputs")
    generated = sorted((output / "generated").glob("*.png"))
    if [p.name for p in generated] != [f"{i:06d}.png" for i in range(1000)]:
        raise ValueError("Expected all 1,000 generated ImageNet class positions")
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    references = prepare_references(output / "references", manifest)
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.transform_input = False
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    real = features(references, model, device)
    fake = features(generated, model, device)
    result = {
        "generated_count": len(fake),
        "reference_count": len(real),
        **score(fake, real),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "mlu"), default="cuda")
    main(parser.parse_args().device)
