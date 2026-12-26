from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("fewshot_anime_face_ddpm", batch_size=4, philox=True)
