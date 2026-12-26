from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("diffusion_aurora_256", batch_size=5, philox=True)
