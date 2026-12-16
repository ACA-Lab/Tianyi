"""Generate short clips with Potat1 on MLU590."""

from tianyi.platforms.MLU_590.text_to_video_sd import prepare, run

if __name__ == "__main__":
    prepare()
    from tianyi.models.potat1.infer import load_pipeline

    run("potat1", load_pipeline)
