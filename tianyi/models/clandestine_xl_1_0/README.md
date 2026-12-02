# Clandestine XL 1.0

Generate a prompt on one A100.

```sh
bash tianyi/models/clandestine_xl_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/clandestine_xl_1_0/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/yodayo-ai/clandestine-xl-1.0/tree/28b7fcc69971b5da1d01ced0be17c67ec9078a07) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model clandestine_xl_1_0
```

The archived detector recorded 67/80 for single objects and 7/20 for two objects. The mean category accuracy is **0.59375**. [GenEval protocol](../../../evaluation/geneval/README.md)
