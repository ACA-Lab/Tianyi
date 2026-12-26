from tianyi.platforms.Ascend_910B.openlrm import load, run


def load_model():
    return load("openlrm_obj_base")


if __name__ == "__main__":
    run(load_model)
