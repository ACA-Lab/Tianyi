"""Generate a 33-frame LTX-2 clip from depth guides on MLU590."""

from tianyi.models.ltx2_depth_control.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    main(
        prepare_server=headless_server,
        server_module="tianyi.platforms.MLU_590.ltx19_server",
    )
