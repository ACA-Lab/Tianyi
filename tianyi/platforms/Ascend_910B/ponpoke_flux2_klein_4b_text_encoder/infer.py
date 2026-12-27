from tianyi.models.ponpoke_flux2_klein_4b_text_encoder.infer import load_pipeline
from tianyi.platforms.Ascend_910B.klein import generate_images
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    generate_images(
        "ponpoke_flux2_klein_4b_text_encoder", load_pipeline, noise=sfu_noise
    )
