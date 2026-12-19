"""Run SkyReels V2 T2V 14B 540P on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.skyreels_native import generate
from tianyi.models.skyreels_v2_t2v_14b_540p_native import infer

if __name__ == "__main__":
    os.environ["TIANYI_SKYREELS_ROOT"] = str(Path(__file__).parent)
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    generate(Path(infer.__file__).with_name("config.json"))
