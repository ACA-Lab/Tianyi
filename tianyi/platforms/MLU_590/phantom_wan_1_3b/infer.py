"""Generate a subject-conditioned video with Phantom-Wan 1.3B on MLU590."""

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    from tianyi.models.phantom_wan_1_3b.infer import main as generate

    set_precision()
    generate(inference_context=torch.inference_mode)


if __name__ == "__main__":
    main()
