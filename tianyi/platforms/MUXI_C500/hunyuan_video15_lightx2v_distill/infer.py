"""Generate four-step HunyuanVideo 1.5 clips with LightX2V on MetaX C500."""

from tianyi.models.hunyuan_video15_lightx2v_distill.infer import main

if __name__ == "__main__":
    main(attention="torch_sdpa")
