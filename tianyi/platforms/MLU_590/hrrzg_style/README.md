# HRRZG Style on MLU590

[HRRZG Style](https://huggingface.co/TheLastBen/hrrzg-style-768px/tree/1e89acb1c0faeb7878a589a7c2da979ffaa757f7) is a Stable Diffusion 1.5 fine-tune based on Fred Herzog's street photography. The launcher downloads the pinned Diffusers checkpoint. The A100 and MLU590 launchers use FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and a CPU noise generator.

## Inference

```sh
bash tianyi/platforms/MLU_590/hrrzg_style/run.sh --prompt 'a bus at a city intersection by hrrzg' --seed 42 --output /outputs/hrrzg_style/street.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hrrzg_style
```

The archived GenEval scores over 100 prompts were 0.63750 on MLU590 and 0.61250 on A100.
