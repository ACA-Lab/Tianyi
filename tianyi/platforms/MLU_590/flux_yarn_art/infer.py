"""Generate yarn illustrations with the FLUX.1-dev Yarn Art LoRA."""

from tianyi.platforms.MLU_590.flux_lora_philox import load_pipeline
from tianyi.platforms.MLU_590.flux_lora_rms_norm import run, use_cpu_rope


def yarn_norm(x, layer):
    from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import rsqrt

    # Reduce each 4096-channel row in the same order as the A100 T5 kernel.
    groups = x.float().square().reshape(-1, 32, 32, 4)
    total = groups[:, 0]
    for group in groups.unbind(1)[1:]:
        total = total + group
    lanes = total[:, :, 0]
    for column in total.unbind(2)[1:]:
        lanes = lanes + column
    while lanes.shape[1] > 1:
        lanes = lanes[:, ::2] + lanes[:, 1::2]
    scale = rsqrt(lanes / 4096 + 1e-6)
    return (x.float() * scale).bfloat16() * layer.weight.detach().cpu()


def prepare(pipe):
    from tianyi.platforms.MLU_590.t5_bf16 import install

    install(pipe.text_encoder_2, length=256, normalize=yarn_norm, attention_chunk=None)


def load_yarn(config):
    return use_cpu_rope(load_pipeline(config, prepare_pipeline=prepare))


if __name__ == "__main__":
    run("flux_yarn_art", __doc__, loader=load_yarn)
