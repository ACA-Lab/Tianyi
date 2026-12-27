"""Predict driving frames with Vista on Ascend 910B."""

from tianyi.models.vista.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main()
