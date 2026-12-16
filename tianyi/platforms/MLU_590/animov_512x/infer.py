"""Generate short clips with Animov 512x on MLU590."""

from tianyi.platforms.MLU_590.text_to_video_sd import prepare, run

if __name__ == "__main__":
    prepare()
    from tianyi.models.animov_512x.infer import load_pipeline

    run("animov_512x", load_pipeline)
