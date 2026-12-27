from tianyi.models.syn_dragons_my.infer import load_model as load_decoder
from tianyi.models.syn_dragons_my.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return load_decoder().to("npu:0")


if __name__ == "__main__":
    main(load_model)
