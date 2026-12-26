# SD Anime Futuristic Armor on MLU590

JhsnT Style4 is a Stable Diffusion 1.5 checkpoint for anime-style armor illustrations. The MLU590 entry uses the same FP16 checkpoint and DDIM settings as A100, with 20 steps at 512 × 512, guidance 7.5, and eta 0. The shared Philox implementation approximates the initial CUDA noise from the request seed. [Checkpoint](https://huggingface.co/Akumetsu971/SD_Anime_Futuristic_Armor/tree/82964ba7cadc866b6b061c980b7bff3ac0b0bbec)

## Inference

```sh
tianyi/platforms/MLU_590/sd_anime_futuristic_armor/run.sh \
    --prompt 'anime knight in futuristic armor' --seed 42 --output /outputs/armor.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sd_anime_futuristic_armor
```
