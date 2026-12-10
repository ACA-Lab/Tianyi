"""Start ComfyUI with MLU NVFP4 decoding and the IEEE precision policy."""

import runpy
import sys

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.comfy_nvfp4 import dequantize_nvfp4
from tianyi.platforms.MLU_590.precision import set_precision


def main(install_backend=None, *, decode_on_cpu=False):
    sys.argv[0] = str(COMFY / "main.py")
    sys.path.insert(0, str(COMFY))
    set_precision(convolution_tf32=False)

    import comfy.options

    comfy.options.enable_args_parsing()
    from comfy.quant_ops import TensorCoreNVFP4Layout

    original = TensorCoreNVFP4Layout.dequantize

    def dequantize(cls, packed, params):
        if decode_on_cpu or packed.device.type == "mlu":
            return dequantize_nvfp4(cls, packed, params)
        return original(packed, params)

    TensorCoreNVFP4Layout.dequantize = classmethod(dequantize)
    if install_backend is not None:
        install_backend()
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
