# FLUX Paper Cutout Style on MLU590

This LoRA gives FLUX.1-dev images a layered paper cutout style. It uses BF16,
1024 × 1024 images, 28 steps and guidance 3.5. Include the author's
`Paper Cutout Style` trigger in your prompt. [Model card](https://huggingface.co/Norod78/Flux_1_Dev_LoRA_Paper-Cutout-Style/blob/5cdd7ac47ad1b99f705ac2a03a39d480d34abb5d/README.md)

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_paper_cutout_style/run.sh --prompt 'a bird on a branch, Paper Cutout Style' --seed 42 --output /outputs/bird.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_paper_cutout_style
```

The benchmark appends the trigger to each of the first 100 GenEval prompts
and scores the images against the original labels. [GenEval protocol](../../../../evaluation/geneval/README.md)
