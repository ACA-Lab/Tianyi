from tianyi.platforms.Ascend_910B.r3gan import CifarLoader, main

if __name__ == "__main__":
    main(
        "r3gan_cifar10",
        sha256="0e20f03cdbf079dadcdc60770c6d96d8d2e4d05054c383939bc00622af945b03",
        loader=CifarLoader,
    )
