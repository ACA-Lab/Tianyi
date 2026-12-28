import os

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sana_wm import gdn, runtime


def main():
    os.environ["GDN_DISABLE_COMPILE"] = "1"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["DISABLE_XFORMERS"] = "1"
    os.environ["SANA_WM_REFINER_FP8_STORAGE"] = "1"
    use_fp32()
    runtime.install()
    gdn.install()

    from tianyi.models.sana_wm.infer import run

    run(device="npu:0")


if __name__ == "__main__":
    main()
