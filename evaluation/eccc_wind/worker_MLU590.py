"""Run the ECCC test split with BF16 autocast on MLU590."""

from evaluation.eccc_wind.worker import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu")
