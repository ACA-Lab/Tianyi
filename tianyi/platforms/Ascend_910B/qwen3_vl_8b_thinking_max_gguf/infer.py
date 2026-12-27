"""Run the Q8_0 model and projector with llama.cpp's CANN backend."""

import os

from tianyi.models.qwen3_vl_8b_thinking_max_gguf.infer import main

if __name__ == "__main__":
    os.environ["GGML_CANN_WEIGHT_NZ"] = "off"
    main(flash_attention="off")
