from tianyi.platforms.Ascend_910B.wan import split_umt5
from tianyi.platforms.Ascend_910B.wan21_fun import main


def split_projections(pipe):
    split_umt5(pipe.text_encoder)


if __name__ == "__main__":
    main("wan21_fun_1_3b_control", prepare=split_projections)
