from tianyi.models.watermark_anything import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

load_model = infer.load_model
image_tensor = infer.image_tensor
embed = infer.embed
recover = infer.recover
to_rgb = infer.to_rgb


def select_device(index):
    use_fp32()
    return f"npu:{index}"


if __name__ == "__main__":
    infer.main(select_device(0))
