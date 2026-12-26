from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("shoe_generator", batch_size=10, philox=True)
