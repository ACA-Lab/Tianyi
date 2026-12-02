# Animagine XL 3.1

Generate a prompt on one A100.

```sh
bash tianyi/models/animagine_xl_3_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_3_1/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 28 steps, guidance 7 and a CUDA random generator at 832 × 1216. [Published checkpoint](https://huggingface.co/cagliostrolab/animagine-xl-3.1/tree/483f0c322568ed13697ed01dd0be07204746d12b) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model animagine_xl_3_1
```

The archived detector recorded 78/80 for single objects and 14/20 for two objects. The mean category accuracy is **0.8375**. [GenEval protocol](../../../evaluation/geneval/README.md)
