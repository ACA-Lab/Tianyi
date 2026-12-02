# SD Anime Futuristic Armor

Generate one image on an A100.

```sh
bash tianyi/models/sd_anime_futuristic_armor/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_anime_futuristic_armor/bench.png
```

The archived run loaded `JhsnT_Style4_step_5000.ckpt` in FP16 using the SD 1.5 YAML, the checkpoint's VAE and a separate CLIP text encoder and tokenizer. Generation uses a CUDA random generator, 512 × 512 images, 20 DDIM steps and guidance scale 7.5. [Model weights](https://huggingface.co/Akumetsu971/SD_Anime_Futuristic_Armor/tree/82964ba7cadc866b6b061c980b7bff3ac0b0bbec) · [Component revisions and sampler settings](config.json)

Run all 100 prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model sd_anime_futuristic_armor
```

The November 7 run scored 39/80 single-object prompts and 2/20 two-object prompts correctly. The mean category accuracy was **0.29375**. [GenEval protocol](../../../evaluation/geneval/README.md)
