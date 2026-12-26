from tianyi.platforms.Ascend_910B.comfy_flux import load_gguf
from tianyi.platforms.Ascend_910B.comfy_kontext import main


def load(graph):
    from comfy_extras.nodes_model_advanced import ModelSamplingFlux

    model, clip, vae, _ = load_gguf(graph, folder="unet")
    options = graph["12"]["inputs"].copy()
    del options["model"]
    shifted = ModelSamplingFlux().patch(model, **options)
    return {"12": shifted, "2": (clip,), "3": (vae,)}


if __name__ == "__main__":
    main("bullerwins_kontext_gguf", load, image="4", prompt="7", seed="13", save="15")
