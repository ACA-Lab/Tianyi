# Waifu Diffusion on MLU590

Waifu Diffusion generates anime-style images with a Stable Diffusion checkpoint. The MLU runner downloads the published FP16 weights, including the original safety checker. GenEval uses 512 × 512 images, 30 PNDM steps and guidance 7.0. [Published model](https://huggingface.co/hakurei/waifu-diffusion/tree/87a6d830b9b23f7e5727f162782cf3f4a7a84be1)

## Inference

```sh
tianyi/platforms/MLU_590/waifu_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model waifu_diffusion
```

MLU590 and A100 both scored 0.4125 on the same 100 GenEval prompts.
