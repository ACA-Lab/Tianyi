from evaluation.syn_dragons_control.evaluate import main
from tianyi.platforms.Ascend_910B.syn_dragons_my.infer import load_model

if __name__ == "__main__":
    main(load_model)
