"""Extract RadImageNet features on MLU590 and compute 2.5D FID."""

import json
from importlib import import_module
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from monai import data, transforms
from monai.metrics.fid import FIDMetric
from radimagenet_models.models.resnet import radimagenet_resnet50

from evaluation.ixi_fid.evaluate_MLU590 import COUNT
from evaluation.ixi_fid.reference import prepare_reference

PLANES = ("XY", "YZ", "ZX")


def features(paths, network, device):
    get_features = import_module("scripts.compute_fid_2-5d_ct").get_features_2p5d
    transform = transforms.Compose(
        [
            transforms.LoadImaged(keys="image"),
            transforms.EnsureChannelFirstd(keys="image"),
            transforms.Orientationd(keys="image", axcodes="RAS"),
            transforms.Spacingd(
                keys="image", pixdim=(0.94, 0.94, 1.36), mode="bilinear"
            ),
            transforms.SpatialPadd(
                keys="image", spatial_size=(256, 256, 128), mode="constant", value=-1000
            ),
            transforms.CenterSpatialCropd(keys="image", roi_size=(256, 256, 128)),
            transforms.ScaleIntensityRanged(
                keys="image",
                a_min=-1000,
                a_max=1000,
                b_min=-1000,
                b_max=1000,
                clip=True,
            ),
        ]
    )
    dataset = data.Dataset([{"image": str(path)} for path in paths], transform)
    loader = data.DataLoader(dataset, batch_size=1, num_workers=6)
    planes = tuple([] for _ in PLANES)
    for item in loader:
        image = item["image"].to(device).as_tensor()
        result = get_features(
            image, network, center_slices=True, center_slices_ratio=0.4, xy_only=False
        )
        for plane, value in zip(planes, result, strict=True):
            plane.append(value.cpu())
    return [torch.vstack(plane).double() for plane in planes]


def main(output):
    torch.set_num_threads(8)
    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    generated = [output / "generated" / f"{i:04d}.nii.gz" for i in range(COUNT)]
    if not all(path.is_file() for path in generated):
        raise ValueError(
            f"Expected {COUNT} numbered NIfTI volumes in {output / 'generated'}"
        )

    reference = output / "reference"
    real = [reference / name for name in sorted(prepare_reference(reference))]
    weights = Path(
        hf_hub_download(
            "MONAI/checkpoints",
            "RadImageNet-ResNet50_notop.pth",
            revision="beae2f570c42c296dffe8de296209c70f0608ae9",
        )
    )
    network = radimagenet_resnet50(model_dir=str(weights.parent), progress=False)
    network.to(device).eval()
    real_features = features(real, network, device)
    generated_features = features(generated, network, device)
    fid = FIDMetric()
    scores = {
        f"FID_{plane}": float(fid(synthetic, reference))
        for plane, synthetic, reference in zip(
            PLANES, generated_features, real_features, strict=True
        )
    }
    scores["FID_mean"] = sum(scores.values()) / len(PLANES)
    (output / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main(Path("/outputs"))
