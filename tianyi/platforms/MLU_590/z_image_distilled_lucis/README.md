# Z-Image Distilled Lucis LoRA on MLU590

This runner applies the rank-256 Lucis LoRA at strength 1.0 to the Z-Image base model. It downloads the pinned checkpoint and the byte-identical adapter from Hugging Face. The model runs in BF16 on MLU590 with model CPU offload, using five steps at guidance 1.0. [Base checkpoint](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021) · [Adapter](https://huggingface.co/coolrna/ZIT_LORA/tree/273cb3171ffe2a9fe7337f2aa9b06bccd726ee98)

```sh
bash tianyi/platforms/MLU_590/z_image_distilled_lucis/run.sh \
    --prompt 'a red fox beside a mountain lake at sunrise' \
    --seed 42 --output /outputs/fox.png
```

GenEval uses the first 100 prompts and one 512 × 512 image per prompt. The aligned run scored **0.86875** on MLU590 and **0.89375** on A100. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_distilled_lucis
```
