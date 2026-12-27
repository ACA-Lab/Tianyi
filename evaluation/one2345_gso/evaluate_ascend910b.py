"""Score One-2-3-45 on the three registered GSO objects on Ascend 910B."""

from evaluation.one2345_gso.evaluate import main

if __name__ == "__main__":
    main(infer_module="tianyi.platforms.Ascend_910B.one2345.infer")
