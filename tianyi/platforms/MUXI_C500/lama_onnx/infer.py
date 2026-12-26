"""Run the FP32 LaMa graph on MetaX C500."""

import onnx
import torch
from onnx2torch import convert

from tianyi.models.lama_onnx.infer import download_model, main


def load_model():
    return convert(onnx.load(download_model())).eval().to("cuda:0")


@torch.inference_mode()
def predict(model, image, mask):
    image = torch.from_numpy(image).to("cuda:0")
    mask = torch.from_numpy(mask).to("cuda:0")
    return model(image, mask).float().cpu().numpy()


if __name__ == "__main__":
    main(load_model, predict)
