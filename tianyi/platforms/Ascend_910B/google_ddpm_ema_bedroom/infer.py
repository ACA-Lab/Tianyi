from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("google_ddpm_ema_bedroom", batch_size=1, philox=True)
