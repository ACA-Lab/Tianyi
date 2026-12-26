"""Generate images with the native SANA-1600M 512px sampler on MetaX C500."""

import os


def main():
    os.environ.setdefault("TRITON_LIBCUDA_PATH", "/opt/maca/tools/cu-bridge/lib")
    os.environ.setdefault("MACA_CLANG_PATH", "/opt/maca/mxgpu_llvm/bin")
    os.environ.setdefault("TRITON_CACHE_DIR", "/hf/triton")

    from tianyi.models.sana_1600m_512.infer import main as run

    run()


if __name__ == "__main__":
    main()
