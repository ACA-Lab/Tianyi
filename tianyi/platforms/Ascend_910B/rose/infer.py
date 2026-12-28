"""Remove a masked object from a video on Ascend 910B."""

from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    from tianyi.models.rose.infer import main

    main(device="npu:0")
