"""Generate a video with sound from a reference image on MLU590."""

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()

    from diffsynth.core.attention.attention import ATTENTION_IMPLEMENTATION

    from tianyi.models.vbvr_ltx23.infer import main

    if ATTENTION_IMPLEMENTATION != "flash_attention_2":
        raise RuntimeError("VBVR-LTX requires Cambricon FlashAttention 2")
    main(device="mlu")
