"""Read source clips and extract motion with the author RAFT implementation."""

import torch
from tools.optical_flow import get_optical_flow
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from torchvision.transforms import CenterCrop, ConvertImageDtype, Resize
from torchvision.transforms.functional import to_pil_image

SIZE = 512
FRAMES = 40


def read_source(path):
    from torchvision.io import read_video

    video = read_video(str(path), pts_unit="sec", output_format="TCHW")[0]
    if len(video) < FRAMES + 1:
        raise ValueError(f"{path} needs at least {FRAMES + 1} frames")
    selected = torch.linspace(0, len(video) - 1, FRAMES + 1).round().long()
    image = to_pil_image(video[0])
    reference = Resize((SIZE, SIZE))(CenterCrop(min(image.size))(image))
    clip = Resize((SIZE, SIZE))(CenterCrop(min(video.shape[-2:]))(video[selected]))
    return reference, clip.contiguous()


def load_raft():
    return (
        raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).eval().requires_grad_(False)
    )


@torch.inference_mode()
def extract_flow(raft, frames):
    device = next(raft.parameters()).device
    pixels = ConvertImageDtype(torch.float32)(frames).unsqueeze(0).to(device)
    return get_optical_flow(
        raft,
        pixel_values=pixels * 2 - 1,
        video_length=len(frames) - 1,
        encode_chunk_size=8,
        num_flow_updates=14,
    ).cpu()
