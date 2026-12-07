"""Restore spatially defocused video with LTX-2.3 IC-LoRA Deblur on MLU590."""

from tianyi.models.ltx23_deblur.infer import main
from tianyi.platforms.MLU_590.ltx_restoration import prepare_server

if __name__ == "__main__":
    main(prepare_server)
