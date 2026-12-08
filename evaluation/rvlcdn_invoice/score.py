"""Score DocuGAN with the archived ImageNet Inception-v3 FID and KID protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.linalg import sqrtm
from torchvision.models import Inception_V3_Weights, inception_v3

from evaluation.rvlcdn_invoice.data import load_references
from tianyi.models.docugan.infer import generate, load_model


@torch.inference_mode()
def extract(images, model):
    device = next(model.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    tensors = []
    for image in images:
        rgb = (
            image.convert("L")
            .convert("RGB")
            .resize((299, 299), Image.Resampling.BILINEAR)
        )
        values = np.asarray(rgb, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(values).permute(2, 0, 1))

    features = []
    for start in range(0, len(tensors), 16):
        batch = torch.stack(tensors[start : start + 16]).to(device)
        features.append(model((batch - mean) / std).float().cpu().numpy())
    return np.concatenate(features)


def frechet_distance(x, y):
    mean_delta = x.mean(0) - y.mean(0)
    regularizer = np.eye(x.shape[1]) * 1e-6
    cov_x = np.cov(x, rowvar=False) + regularizer
    cov_y = np.cov(y, rowvar=False) + regularizer
    cov_mean = sqrtm(cov_x @ cov_y)
    if not np.isfinite(cov_mean).all() or np.max(np.abs(cov_mean.imag)) > 1e-3:
        raise ValueError("Invalid FID covariance square root")
    return float(mean_delta @ mean_delta + np.trace(cov_x + cov_y - 2 * cov_mean.real))


def polynomial_kid(x, y):
    gamma = 1 / x.shape[1]
    xx = (gamma * x @ x.T + 1) ** 3
    yy = (gamma * y @ y.T + 1) ** 3
    xy = (gamma * x @ y.T + 1) ** 3
    return float(
        (xx.sum() - np.trace(xx)) / (len(x) * (len(x) - 1))
        + (yy.sum() - np.trace(yy)) / (len(y) * (len(y) - 1))
        - 2 * xy.mean()
    )


def main(*, generation_device="cuda:0", feature_device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["docugan"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    references = load_references(config)
    generator = load_model(generation_device)
    generated = [
        generate(generator, config["seed"] + index) for index in range(config["count"])
    ]
    del generator
    output_images = args.output_dir / "generated"
    output_images.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(generated):
        image.save(output_images / f"docugan-{index:04d}.png")

    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.transform_input = False
    model.fc = torch.nn.Identity()
    model.eval().to(feature_device)
    real = extract(references, model)
    fake = extract(generated, model)
    np.savez_compressed(
        args.output_dir / "inception_features.npz", reference=real, generated=fake
    )
    metrics = {
        "fid": frechet_distance(fake, real),
        "kid_polynomial_unbiased_u_statistic": polynomial_kid(fake, real),
        "generated_count": len(fake),
        "reference_count": len(real),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
