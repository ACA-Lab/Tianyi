from tianyi.models.ghibli_kontext_lora.infer import resize_image
from tianyi.platforms.Ascend_910B.kontext import main

if __name__ == "__main__":
    main("ghibli_kontext_lora", prepare_image=resize_image, cpu_generator=True)
