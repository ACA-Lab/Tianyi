from tianyi.models.klein_ghost_mannequin.infer import load_pipeline
from tianyi.platforms.Ascend_910B.klein import generate_images

if __name__ == "__main__":
    generate_images("klein_ghost_mannequin", load_pipeline)
