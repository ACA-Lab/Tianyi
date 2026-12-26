from tianyi.models.projected_gan import run_cli
from tianyi.platforms.Ascend_910B.gan import generate

if __name__ == "__main__":
    generate("projected_gan_abstract_expressionism", run_cli, freeze_weights=True)
