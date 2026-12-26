from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("sd_aurora_128", batch_size=10, philox=True)
