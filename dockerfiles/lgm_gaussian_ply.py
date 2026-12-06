"""Write Gaussian splats with the LGM PLY layout."""

from pathlib import Path

import torch
from core.options import Options


def _inverse_sigmoid(value: torch.Tensor) -> torch.Tensor:
    value = value.float().clamp(1e-6, 1 - 1e-6)
    return torch.log(value / (1 - value))


class GaussianRenderer:
    def __init__(self, opt: Options):
        self.opt = opt

    def save_ply(
        self, gaussians: torch.Tensor, path: str | Path, compatible: bool = True
    ) -> None:
        assert gaussians.shape[0] == 1, "only batch size 1 is supported"
        means3d = gaussians[0, :, 0:3].detach().float()
        opacity = gaussians[0, :, 3:4].detach().float()
        scales = gaussians[0, :, 4:7].detach().float()
        rotations = gaussians[0, :, 7:11].detach().float()
        shs = gaussians[0, :, 11:14].detach().float()

        mask = opacity.squeeze(-1) >= 0.005
        means3d = means3d[mask]
        opacity = opacity[mask]
        scales = scales[mask]
        rotations = rotations[mask]
        shs = shs[mask]

        if compatible:
            opacity = _inverse_sigmoid(opacity)
            scales = torch.log(scales + 1e-8)
            shs = (shs - 0.5) / 0.28209479177387814

        attributes = (
            torch.cat([means3d, shs, opacity, scales, rotations], dim=1).cpu().numpy()
        )
        properties = [
            "x",
            "y",
            "z",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        ]
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(attributes)}",
        ]
        header.extend(f"property float {name}" for name in properties)
        header.append("end_header")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = attributes.astype("<f4", copy=False).tobytes(order="C")
        destination.write_bytes(("\n".join(header) + "\n").encode("ascii") + payload)
