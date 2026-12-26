from tianyi.models.vavae_imagenet256 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return infer.load_model("npu:0", weights_only=True)


if __name__ == "__main__":
    infer.main(load_model)
