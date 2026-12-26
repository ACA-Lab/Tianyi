# Z-Image Alexandra Chando LoRA on MLU590

This entry applies the Alexandra Chando LoRA from the Z-Image-Lora collection to the pinned BF16 Z-Image-Turbo base. It uses adapter weight 1.0, nine steps, guidance 0 and 512 × 512 output, with the same CPU generator as the A100 benchmark. [Model weights](https://huggingface.co/nphSi/Z-Image-Lora/tree/f452fa0701d02571d7fb1edbcd7654a4e0244676)

## Inference

```sh
bash tianyi/platforms/MLU_590/z_image_alexandra_chando/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/z-image.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_alexandra_chando
```

The evaluator generates one image for each of the first 100 GenEval prompts.
