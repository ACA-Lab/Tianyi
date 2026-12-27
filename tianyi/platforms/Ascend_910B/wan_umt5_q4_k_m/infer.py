from tianyi.models.wan_umt5_q4_k_m import infer
from tianyi.platforms.Ascend_910B.comfy_wan import gguf_clip_loader
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_encoder():
    use_fp32()
    return infer.load_encoder(loader=gguf_clip_loader())


if __name__ == "__main__":
    infer.main(load=load_encoder)
