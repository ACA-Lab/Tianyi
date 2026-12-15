"""Run SkyReels V2 DF 1.3B 540P on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.skyreels_native import generate
from tianyi.models.skyreels_v2_df_1_3b_540p_native import infer

if __name__ == "__main__":
    os.environ["TIANYI_SKYREELS_ROOT"] = "/opt/tianyi/skyreels-df"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    generate(Path(infer.__file__).with_name("config.json"))
