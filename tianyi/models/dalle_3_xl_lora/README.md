# DALL-E 3 XL LoRA

The archived GenEval run attached the adapter to Juggernaut XL v5 at the default scale. It used one A100 with FP16, 512 × 512 images, 50 Euler steps, guidance 7.5 and a CPU noise generator. The launcher loads the same Juggernaut checkpoint through the SDXL single-file converter. [LoRA](https://huggingface.co/ehristoforu/dalle-3-xl/tree/0259dcae0aeaaa6704368d447baaebc89387a707) · [Juggernaut XL v5](https://huggingface.co/RunDiffusion/Juggernaut-XL-v5/tree/ad47d684ce9eb77aa07c6a7f8c201e9779326df9)

```sh
bash tianyi/models/dalle_3_xl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_3_xl_lora/bench.png
python3 evaluation/geneval/evaluate.py --model dalle_3_xl_lora
```

GenEval accepted 80 of 80 single-object images and 13 of 20 two-object images. The category mean was **0.825**. [Evaluation](../../../evaluation/geneval)
