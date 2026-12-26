# Woolitize 768 SD 1.5 on MLU590

This Woolitize checkpoint gives Stable Diffusion images a felt and yarn texture. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/plasmo/woolitize-768sd1-5/tree/22c3655f77c6ac574a36ae2445c4432201cee9e1)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/woolitize/sample.png`.

```sh
bash tianyi/platforms/MLU_590/woolitize/run.sh \
  --prompt 'a woolen model of a campsite with two blue tents' --seed 42 --output /outputs/woolitize/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63750**, with 74/80 and 7/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model woolitize
```

Images, detector results and `geneval_metrics.json` go to `outputs/woolitize/geneval100-mlu590/`.
