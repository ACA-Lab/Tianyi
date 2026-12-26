# Few-shot Anime Face DDPM on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/xchuan/ddpm-fewshot_anime_face) and [A100 settings](../../../models/fewshot_anime_face_ddpm/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fewshot_anime_face_ddpm/run.sh --seed 42 --output-dir /outputs/fewshot_anime_face_ddpm
```

Compare 1,000 samples in four groups of 250 with all 898 [AniGAN testA faces](https://github.com/bing-li-ai/AniGAN#datasets) using FID and KID.

```bash
python3 -m evaluation.anigan_test.evaluate_ascend910b --model fewshot_anime_face_ddpm
```
