"""Reconstruct video with the LightX2V Wan2.1 VAE on MLU590."""


def configure_runtime():
    from comfy.cli_args import args

    from tianyi.platforms.MLU_590.precision import set_precision

    args.disable_xformers = True
    args.use_pytorch_cross_attention = True
    set_precision()


if __name__ == "__main__":
    configure_runtime()

    from tianyi.models.lightx2v_wan21_vae.infer import main

    main(device="mlu:0")
