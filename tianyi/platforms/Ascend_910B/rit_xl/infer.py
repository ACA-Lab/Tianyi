"""Sample ImageNet classes with RiT-XL/16 on Ascend 910B."""

from functools import partial

from tianyi.models.imagenet_sampling import main
from tianyi.models.rit_xl.infer import generate, load_model, save
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(partial(load_model, device="npu:0"), generate, __doc__, save=save)
