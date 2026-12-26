# DALL-E 3 XL LoRA on MLU590

[DALL-E 3 XL LoRA](https://huggingface.co/ehristoforu/dalle-3-xl/tree/0259dcae0aeaaa6704368d447baaebc89387a707) is an SDXL adapter. The launcher downloads the pinned [Juggernaut XL v5](https://huggingface.co/RunDiffusion/Juggernaut-XL-v5/tree/ad47d684ce9eb77aa07c6a7f8c201e9779326df9) checkpoint and applies the adapter at its default scale. It shares the A100 sampling configuration: FP16, 512 × 512, 50 Euler steps, guidance 7.5 and a CPU noise generator.

## Inference

```sh
bash tianyi/platforms/MLU_590/dalle_3_xl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_3_xl_lora/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dalle_3_xl_lora
```

The MLU590 launcher generates the images and the shared GenEval scorer runs on CPU. The archived scores over 100 prompts were 0.80000 on MLU590 and 0.82500 on A100.
