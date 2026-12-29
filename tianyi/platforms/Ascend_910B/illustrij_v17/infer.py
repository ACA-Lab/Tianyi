"""Render the Illustrij v17 workflow on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_sd import cpu_sampling, main, render


def generate(graph, requests):
    with cpu_sampling():
        render(graph, requests)


if __name__ == "__main__":
    main(
        "illustrij_v17",
        generate,
        extra_args=(
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-pinned-memory",
        ),
    )
