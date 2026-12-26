"""Generate a video with Helios-Distilled on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models.helios_distilled import infer


def seed_upsampling(row, sampling):
    # Helios draws noise for both upsampling stages on the device.
    torch.cuda.manual_seed_all(row["seed"])
    return {}


if __name__ == "__main__":
    with sdpa_kernel(SDPBackend.MATH):
        infer.run_cli(
            partial(infer.load_pipeline, pipeline_class=infer.HeliosPyramidPipeline),
            Path(infer.__file__).with_name("config.json"),
            save_video=infer.write_truncated_video,
            request_inputs=seed_upsampling,
        )
