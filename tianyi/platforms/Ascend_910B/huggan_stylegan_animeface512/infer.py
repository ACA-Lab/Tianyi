from tianyi.models.genforce_stylegan import main
from tianyi.platforms.Ascend_910B.gan import generate

if __name__ == "__main__":
    generate("huggan_stylegan_animeface512", main)
