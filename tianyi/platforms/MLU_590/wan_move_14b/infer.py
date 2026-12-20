"""Run the shared Wan-Move image and trajectory pipeline on MLU590."""

from tianyi.models.wan_move_14b.infer import main


def configure_mlu():
    import torch

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.mlu.set_device(0)
    set_precision()


if __name__ == "__main__":
    configure_mlu()
    main()
