# Ghibli Diffusion on MLU590

This Stable Diffusion fine-tune produces hand-painted animation-style illustrations. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/Ghibli-Diffusion/tree/7600fd7538c9030fb60fa7bca17bf048c86466b3)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/ghibli_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/ghibli_diffusion/run.sh \
  --prompt 'a small bakery on a hillside, ghibli style' --seed 42 --output /outputs/ghibli_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63750**, with 78/80 and 6/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ghibli_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/ghibli_diffusion/geneval100-mlu590/`.
