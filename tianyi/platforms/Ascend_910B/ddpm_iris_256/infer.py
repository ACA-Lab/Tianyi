from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("ddpm_iris_256", batch_size=4, philox=True)
