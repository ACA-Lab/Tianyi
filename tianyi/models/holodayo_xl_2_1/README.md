# Holodayo XL 2.1

Generate a prompt on one A100.

```sh
bash tianyi/models/holodayo_xl_2_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/holodayo_xl_2_1/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/yodayo-ai/holodayo-xl-2.1/tree/c14002737ec878c59da83d5657060e0993dfdb24) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model holodayo_xl_2_1
```

The archived detector recorded 73/80 for single objects and 10/20 for two objects. The mean category accuracy is **0.70625**. [GenEval protocol](../../../evaluation/geneval/README.md)
