# Animagine XL 3.0

Generate a prompt on one A100.

```sh
bash tianyi/models/animagine_xl_3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_3_0/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 28 steps, guidance 7 and a CUDA random generator at 832 × 1216. [Published checkpoint](https://huggingface.co/cagliostrolab/animagine-xl-3.0/tree/d02fc0b0b01a6fbbe9bfca4db176c1f065663b2a) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model animagine_xl_3_0
```

The archived detector recorded 79/80 for single objects and 15/20 for two objects. The mean category accuracy is **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)
