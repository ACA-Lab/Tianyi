"""Animate a still with the LingBot World V2 14B Q6_K ComfyUI workflow."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp


def bind_sampler_prompt(graph, request):
    graph["7"]["inputs"]["prompt_text"] = request["prompt"]


def main(*, extra_server_args=()):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="2",
        seed_nodes=("7",),
        seed_field="seed",
        save_node="8",
        configure_input=bind_sampler_prompt,
        encode=partial(encode_webp, fps=16),
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
