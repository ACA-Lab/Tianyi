"""Caption images with Qwen3-VL Thinking MAX Q8_0 on MetaX C500."""

import os

from tianyi.models.qwen3_vl_8b_thinking_max_gguf.infer import main

if __name__ == "__main__":
    os.environ["LLAMA_ARG_FLASH_ATTN"] = "off"
    os.environ["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    os.environ["GGML_CUDA_DISABLE_FUSION"] = "1"
    main()
