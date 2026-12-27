from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("yi_syllable_diffusion", batch_size=20, philox=True)
