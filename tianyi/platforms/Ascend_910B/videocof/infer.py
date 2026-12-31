"""Edit one video or a VideoCoF request list on Ascend 910B."""

import os

from tianyi.models.videocof.infer import main

if __name__ == "__main__":
    os.environ.update(
        VIDEOCOF_SOURCE="/opt/tianyi/videocof",
        PYTHONPATH="/workspace:/opt/tianyi/videocof:/opt/sd1:/opt/kleinkv:/opt/wan:/opt/comfy",
        PLATFORM="ascend_npu",
        TORCH_COMPILE_DISABLE="1",
        XFORMERS_DISABLED="1",
        VIDEOX_ATTENTION_TYPE="SDPA",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
    )
    main(workers=1)
