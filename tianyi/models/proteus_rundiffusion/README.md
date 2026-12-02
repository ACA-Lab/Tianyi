# Proteus RunDiffusion

Generate a prompt on one A100.

```sh
bash tianyi/models/proteus_rundiffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_rundiffusion/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 20 steps, guidance 7 and a CUDA random generator at 768 × 768. [Published checkpoint](https://huggingface.co/dataautogpt3/Proteus-RunDiffusion/tree/d65461fa756243981751c2cc895889af911bb045) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_rundiffusion
```

The archived detector recorded 79/80 for single objects and 8/20 for two objects. The mean category accuracy is **0.69375**. [GenEval protocol](../../../evaluation/geneval/README.md)
