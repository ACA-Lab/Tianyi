from tianyi.platforms.Ascend_910B.score_sde import run_custom, validate_celeba_image

if __name__ == "__main__":
    run_custom("scoresdeve_ema_celeba64", validate_image=validate_celeba_image)
