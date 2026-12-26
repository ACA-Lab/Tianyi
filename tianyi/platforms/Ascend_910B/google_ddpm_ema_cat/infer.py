from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("google_ddpm_ema_cat", batch_size=5, philox=True)
