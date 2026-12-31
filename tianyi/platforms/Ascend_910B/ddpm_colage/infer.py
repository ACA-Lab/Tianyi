from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("ddpm_colage", batch_size=1, philox=True)
