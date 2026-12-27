import torch
from huggingface_hub import hf_hub_download

from tianyi.models.fbanime_gan.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.fbanime_gan.graph import Graph


def load_graph(source, filename):
    return Graph(hf_hub_download(filename=filename, **source), "npu:0")


@torch.inference_mode()
def generate(mapping, synthesis, latent, psi, noise):
    mapped = mapping(
        z=torch.from_numpy(latent).to("npu:0"), psi=torch.from_numpy(psi).to("npu:0")
    )
    image = synthesis(w=mapped, noise=torch.from_numpy(noise).to("npu:0"))
    return image.cpu().numpy()


if __name__ == "__main__":
    use_fp32()
    main(load_graph, generate=generate)
