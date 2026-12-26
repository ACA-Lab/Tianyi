"""Run both 7th Heaven Izumi Abyssdiff sampling passes on one MLU590."""

from tianyi.models.seventh_heaven_izumi_karras.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    main(prepare_adapter=prepare_native_server)
