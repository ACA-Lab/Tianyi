"""Run Wan 2.2 Scat I2V on MLU590."""

from tianyi.platforms.MLU_590.wan_modelopt import run


def load_pipeline(config):
    from tianyi.models.wan22_scat_i2v.infer import load_pipeline as load_wan

    return load_wan(config)


if __name__ == "__main__":
    run(
        "wan22_scat_i2v",
        load_pipeline,
        image_conditioned=True,
    )
