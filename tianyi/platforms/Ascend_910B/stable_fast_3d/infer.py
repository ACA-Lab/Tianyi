from tianyi.models.stable_fast_3d import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    model = infer.load_model(device="npu:0")
    # Mesh extraction and texture baking use the CPU extensions.
    model.isosurface_helper.cpu()
    model.bbox = model.bbox.cpu()
    return model


if __name__ == "__main__":
    infer.main(load_model)
