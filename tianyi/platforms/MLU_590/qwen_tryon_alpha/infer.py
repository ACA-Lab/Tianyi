"""Run the FoxBaze try-on workflow on MLU590."""

from tianyi.models.qwen_tryon_alpha.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    main(prepare_adapter=headless_server)
