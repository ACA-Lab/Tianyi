from pathlib import Path

from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.comfy_klein import RandomNoise, render
from tianyi.platforms.Ascend_910B.comfy_sd import main
from tianyi.platforms.Ascend_910B.cpu_noise import start_generator


def generate(graph, requests):
    import comfy.sample
    import nodes

    def prepare_noise(latent, seed, noise_inds=None):
        if noise_inds is not None:
            return original(latent, seed, noise_inds)
        return RandomNoise(worker, seed).generate_noise({"samples": latent})

    models = {}
    original = comfy.sample.prepare_noise
    with start_generator() as worker, fp32_attention(query_chunk=1024):
        comfy.sample.prepare_noise = prepare_noise
        try:
            for request in requests:
                graph["3"]["inputs"]["text"] = request["prompt"]
                for key in ("6", "13"):
                    graph[key]["inputs"]["seed"] = request["seed"]
                image = render(
                    graph, nodes.NODE_CLASS_MAPPINGS.__getitem__, models, save_node="8"
                )
                output = Path(request["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                image.save(output, compress_level=4)
        finally:
            comfy.sample.prepare_noise = original


if __name__ == "__main__":
    main(
        "fuzzyhazel",
        generate,
        extra_args=("--disable-metadata", "--use-pytorch-cross-attention"),
    )
