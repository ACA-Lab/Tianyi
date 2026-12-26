"""Run the ZipMo sparse planner on one MLU590."""

import torch
import torch_mlu  # noqa: F401
from zipmo.planner import ZipMoPlanner_Sparse

from tianyi.models.zipmo_sparse.infer import main


def build_planner(*, vae):
    planner = ZipMoPlanner_Sparse(vae=vae)
    original_denormalize = planner.denormalize_latents

    def denormalize(latents):
        # Preserve ZipMo's FP64 VAE statistics and arithmetic before decoding.
        return original_denormalize(latents.cpu()).to(latents.device)

    planner.denormalize_latents = denormalize
    return planner


if __name__ == "__main__":
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    main(device="mlu:0", planner_factory=build_planner)
