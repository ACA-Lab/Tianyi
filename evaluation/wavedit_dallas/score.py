"""Extract MedicalNet features and score the archived 3D distribution protocol."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from resnet import resnet50
from torch.nn import functional as F

from .metrics import frechet, kid

DIMENSIONS = (182, 218, 182)


@torch.inference_mode()
def features(model, paths):
    device = next(model.parameters()).device
    vectors = []
    for path in paths:
        data = nib.load(path).get_fdata(dtype=np.float32)
        if data.shape != DIMENSIONS or not np.isfinite(data).all():
            raise ValueError(f"Unexpected MRI geometry or values in {path}")
        x = torch.from_numpy(data.copy())[None, None].to(device)
        x = F.interpolate(
            x, size=(128, 128, 128), mode="trilinear", align_corners=False
        )
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
        vectors.append(
            F.adaptive_avg_pool3d(x, 1).flatten().cpu().numpy().astype(np.float64)
        )
    return np.stack(vectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu", action="store_true", help="Extract MedicalNet features on CPU"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    checkpoint = hf_hub_download(
        "TencentMedicalNet/MedicalNet-Resnet50",
        "resnet_50_23dataset.pth",
        revision="02061bf3be4aefd33724688f16dbcc058cdf1f13",
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {
        k.removeprefix("module."): v for k, v in state.get("state_dict", state).items()
    }
    model = resnet50(
        sample_input_D=128,
        sample_input_H=128,
        sample_input_W=128,
        num_seg_classes=2,
        shortcut_type="B",
        no_cuda=args.cpu,
    )
    for key in list(state):
        if key.startswith("conv_seg."):
            del state[key]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith("conv_seg.") for key in missing):
        raise ValueError("MedicalNet checkpoint does not cover the scored backbone")
    model = model.to("cpu" if args.cpu else "cuda").eval()

    output = Path("/outputs")
    generated = [
        output
        / "generated"
        / f"sample_{i:03d}/age_45.00/WaveDiT_age_45.00_sample000.nii.gz"
        for i in range(100)
    ]
    subjects = json.loads(Path(__file__).with_name("subjects.json").read_text())
    reference = [
        output / "reference" / f"{row['participant']}_mni_normalized.nii.gz"
        for row in subjects
    ]
    x, y = features(model, generated), features(model, reference)
    np.savez_compressed(output / "features.npz", generated=x, reference=y)
    metrics = {
        "fid": frechet(x, y),
        "kid": kid(x, y),
        "generated_count": len(x),
        "reference_count": len(y),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
