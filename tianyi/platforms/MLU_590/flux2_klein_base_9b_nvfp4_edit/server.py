"""Start the Klein Base 9B ComfyUI server."""

from tianyi.platforms.MLU_590.comfy_nvfp4_server import main

if __name__ == "__main__":
    main(decode_on_cpu=True)
