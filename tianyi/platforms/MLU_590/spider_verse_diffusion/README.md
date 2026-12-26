# Spider-Verse Diffusion on MLU590

This Stable Diffusion fine-tune produces comic-style illustrations. Use `spiderverse style` in a prompt to select the published style. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/spider-verse-diffusion/tree/c983e255871e529819475eae9d8458b26f31486d)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/spider_verse_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/spider_verse_diffusion/run.sh \
  --prompt 'a city rooftop in the rain, spiderverse style' --seed 42 --output /outputs/spider_verse_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.67500**, with 76/80 and 8/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model spider_verse_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/spider_verse_diffusion/geneval100-mlu590/`.
