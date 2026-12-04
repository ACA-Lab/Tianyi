# Z-Image Distilled Lucis LoRA

Apply the rank-256 Lucis LoRA to Z-Image in BF16 on an A100. Sampling uses
five steps at guidance 1.0. The launcher downloads the base and a
byte-identical copy of the adapter from Hugging Face.
[Base model](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021) · [Author adapter](https://civitai.com/api/download/models/2723334) · [Adapter mirror](https://huggingface.co/coolrna/ZIT_LORA/blob/273cb3171ffe2a9fe7337f2aa9b06bccd726ee98/RedCraft-RedZDX-v3-ZIB-Distilled-Lucis-LoRA-r256.safetensors)

```sh
bash tianyi/models/z_image_distilled_lucis/run.sh \
    --prompt 'a red fox beside a mountain lake at sunrise' \
    --output /outputs/fox.png
python3 -m evaluation.geneval.evaluate --model z_image_distilled_lucis
```

The archived run scored **0.89375** on the first 100 GenEval prompts at
512 × 512, with one image per prompt.
