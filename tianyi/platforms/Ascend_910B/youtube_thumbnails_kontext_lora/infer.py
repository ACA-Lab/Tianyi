from tianyi.models.youtube_thumbnails_kontext_lora.infer import thumbnail_crop
from tianyi.platforms.Ascend_910B.kontext import main

if __name__ == "__main__":
    main("youtube_thumbnails_kontext_lora", prepare_image=thumbnail_crop)
