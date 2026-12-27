from tianyi.platforms.Ascend_910B.euler_scalars import load_with_clip_activations
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("kohaku_xl_epsilon", load_with_clip_activations)
