"""Generate video with Wan2.1 LightX2V Step Distill on MetaX C500."""

import os
from pathlib import Path


def main():
    os.environ.update(PLATFORM="metax_cuda", DTYPE="BF16", SENSITIVE_LAYER_DTYPE="None")
    from tianyi.models.wan21_t2v_lightx2v_distill import infer

    infer.generate(
        Path(infer.__file__).with_name("config.json"),
        sampling_overrides={
            "denoising_step_list": [1000, 750, 500, 250],
            "double_precision_rope": True,
            "fps": 16,
            "rope_type": "torch_complex_rope",
        },
    )


if __name__ == "__main__":
    main()
