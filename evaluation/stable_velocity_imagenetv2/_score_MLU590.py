"""Extract pool3 features on MLU and compute FID and FP64 KID on the host."""

from tianyi.platforms.MLU_590.precision import set_precision

from .score import main

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", kid_device="cpu", save_features=True)
