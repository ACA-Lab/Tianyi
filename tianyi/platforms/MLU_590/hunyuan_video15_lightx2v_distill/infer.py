"""Generate HunyuanVideo 1.5 in four BF16 denoising steps on MLU590."""

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()

    from tianyi.models.hunyuan_video15_lightx2v_distill.infer import main

    main()
