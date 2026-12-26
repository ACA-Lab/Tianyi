from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("pokemon_ddpm_32", batch_size=4, philox=True)
