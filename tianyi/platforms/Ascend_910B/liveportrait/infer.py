"""Animate a portrait from a driving video or motion template on Ascend 910B."""

from tianyi.models.liveportrait.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main()
