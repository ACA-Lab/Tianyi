"""Run FakeVace2.2 on MLU590 with FP32 patch embeddings."""

from tianyi.models.fakevace_22_fp32_conv.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    main("tianyi.platforms.MLU_590.fakevace_22_fp32_conv.server", prepare_native_server)
