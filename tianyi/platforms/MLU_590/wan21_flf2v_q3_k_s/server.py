"""Run FLF2V self-attention and UniPC on MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_unipc import install
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan21_i2v_fusionx_q6_k.server import prepare_attention


def solve_coefficients(matrix, rhs):
    if matrix.device.type != "mlu":
        return torch.linalg.solve(matrix, rhs)

    # UniPC only solves systems of order 1–3. Keep the elimination on the MLU.
    size = matrix.shape[0]
    if size not in (1, 2, 3) or matrix.shape != (size, size) or rhs.shape != (size,):
        raise ValueError("Expected a square UniPC system of order 1–3")
    system = torch.cat((matrix, rhs[:, None]), dim=1)
    for i in range(size):
        pivot = system[i] / system[i, i]
        system = torch.stack(
            [pivot if j == i else system[j] - system[j, i] * pivot for j in range(size)]
        )
    return system[:, -1]


def prepare():
    # CFG batches two predictions over 13 latent frames of 80 × 45 patches.
    prepare_attention((2, 40, 13 * 80 * 45, 128))
    install(solve_coefficients)


if __name__ == "__main__":
    run(prepare)
