from tianyi.platforms.Ascend_910B.euler_scalars import load_with_clip_activations
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("playground_v2_512px_base", load_with_clip_activations)
