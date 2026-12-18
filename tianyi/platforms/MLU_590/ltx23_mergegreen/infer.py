"""Bridge two video segments with MergeGreen on MLU590."""

import os

from tianyi.models.ltx23_mergegreen.infer import main
from tianyi.platforms.MLU_590.ltx_restoration import prepare_server

if __name__ == "__main__":
    os.environ["TORCH_ALLOW_TF32_CNNL_OVERRIDE"] = "1"
    main(prepare_server)
