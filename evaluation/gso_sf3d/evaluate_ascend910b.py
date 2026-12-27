from evaluation.gso_sf3d.score import main
from tianyi.platforms.Ascend_910B.stable_fast_3d.infer import load_model

if __name__ == "__main__":
    main(load_model)
