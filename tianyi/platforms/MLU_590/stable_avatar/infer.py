"""Animate a portrait with StableAvatar on one MLU590."""

from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(checkpoint, config):
    from wan.utils.fp8_optimization import replace_parameters_by_name

    from tianyi.models.stable_avatar.infer import load_pipeline as load_avatar

    pipe = load_avatar(checkpoint, config, low_cpu_mem_usage=False)
    replace_parameters_by_name(pipe.transformer, ["modulation"], device="mlu:0")
    for model in (
        pipe.text_encoder,
        pipe.vae,
        pipe.transformer,
        pipe.clip_image_encoder,
        pipe.wav2vec,
    ):
        model.to("mlu:0")
    return pipe


if __name__ == "__main__":
    set_precision()

    from tianyi.models.stable_avatar.infer import main

    main(loader=load_pipeline, device="mlu:0")
