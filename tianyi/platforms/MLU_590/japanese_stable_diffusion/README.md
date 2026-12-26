# rinna Japanese Stable Diffusion on MLU590

This Stable Diffusion model was trained for Japanese prompts and uses a Japanese T5 tokenizer with a 77-token context. On MLU590 the UNet and text encoder run in FP16 and the VAE decodes in FP32. The archived setup generated 512 × 512 images with 50 PNDM steps and guidance 7.5. [ModelScope checkpoint](https://modelscope.cn/models/rinna/japanese-stable-diffusion/summary)

## Inference

The shared image downloads the pinned checkpoint from ModelScope.

```sh
bash tianyi/platforms/MLU_590/japanese_stable_diffusion/run.sh \
  --prompt '公園のベンチの写真' --seed 42 \
  --output /outputs/japanese_stable_diffusion/bench.png
```

## Evaluation

GenEval generates images for the first 100 English prompts on MLU590 and scores them on CPU. The archived score was **0.13125**, with 21/80 single-object images and 0/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model japanese_stable_diffusion
```
