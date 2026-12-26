"""Run both Realistic Vision v5.0 sampling passes on one MLU590."""

from tianyi.models.realistic_vision_v5_0_karras.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    main(prepare_adapter=prepare_native_server)
