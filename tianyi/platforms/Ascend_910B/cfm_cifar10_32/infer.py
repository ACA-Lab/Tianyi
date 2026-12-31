from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("cfm_cifar10_32", batch_size=1, philox=True)
