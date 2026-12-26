import torch

from tianyi.models.lama_onnx.infer import download_model, main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.lama_onnx.graph import LaMa


def load_model():
    use_fp32()
    return LaMa(download_model(), torch.device("npu:0"))


@torch.inference_mode()
def predict(model, image, mask):
    source = torch.from_numpy(image).to(model.device)
    region = torch.from_numpy(mask).to(model.device)
    return model(source, region).cpu().numpy()


if __name__ == "__main__":
    main(load_model, predict)
