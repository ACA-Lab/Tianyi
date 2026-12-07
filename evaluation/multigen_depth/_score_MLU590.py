"""Score MultiGen depth with DPT Large on MLU590."""

from tianyi.platforms.MLU_590.controlnet_union_promax.infer import configure_precision

if __name__ == "__main__":
    configure_precision()
    from ._score import main

    main(device="mlu:0")
