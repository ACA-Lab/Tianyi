# Kohaku XL Epsilon

Generate a prompt on one A100.

```sh
bash tianyi/models/kohaku_xl_epsilon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_epsilon/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/KBlueLeaf/Kohaku-XL-Epsilon/tree/027c49d8639f637a6e5009ea975e046f58b3d8ff) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model kohaku_xl_epsilon
```

The archived detector recorded 21/80 for single objects and 0/20 for two objects. The mean category accuracy is **0.13125**. [GenEval protocol](../../../evaluation/geneval/README.md)
