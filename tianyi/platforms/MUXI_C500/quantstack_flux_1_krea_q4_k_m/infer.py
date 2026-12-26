"""Generate images with the Q4_K_M FLUX.1 Krea checkpoint on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import download_weight, run_text_workflow
from tianyi.models.quantstack_flux_1_krea_q4_k_m import infer as a100


def resolve_weight(spec):
    if spec["folder"] == "vae":
        spec = {
            **spec,
            "repo_id": "AI-ModelScope/FLUX.1-dev",
            "modelscope_revision": "a23b462e3c4e0923fa80e4a077d0f60c42825316",
            "sha256": "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
        }
    return download_weight(spec)


if __name__ == "__main__":
    run_text_workflow(
        Path(a100.__file__).parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="krea",
        resolve=resolve_weight,
        extra_server_args=("--disable-dynamic-vram",),
    )
