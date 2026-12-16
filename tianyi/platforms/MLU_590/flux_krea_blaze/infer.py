"""Run the FLUX-Krea-BLAZE workflow on MLU590."""

from tianyi.models.flux_krea_blaze.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    main(
        prepare_adapter=prepare_native_server,
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
