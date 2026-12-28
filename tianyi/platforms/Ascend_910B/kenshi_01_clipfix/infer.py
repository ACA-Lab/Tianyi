from tianyi.models.kenshi_01_clipfix.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("kenshi_01_clipfix", load_pipeline)
