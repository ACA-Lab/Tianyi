"""Caption an image with the MLU590 build of llama-mtmd-cli."""

import os

from tianyi.models.qwen3_vl_8b_thinking_max_gguf.infer import main

BIN = "/opt/tianyi/qwen3-vl-gguf"
TORCH_LIB = "/torch/venv3/pytorch/lib/python3.12/site-packages/torch/lib"

if __name__ == "__main__":
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
        [BIN, TORCH_LIB, "/usr/local/neuware/lib64", os.environ["LD_LIBRARY_PATH"]]
    )
    main(llama=f"{BIN}/llama-mtmd-cli")
