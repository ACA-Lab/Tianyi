# Fluently XL Final

Generate a prompt on one A100.

```sh
bash tianyi/models/fluently_xl_final/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fluently_xl_final/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 20 steps, guidance 7 and a CUDA random generator at 768 × 768. [Published checkpoint](https://huggingface.co/fluently/Fluently-XL-Final/tree/702ff88eefe04510f69707bb7bb960408b2674be) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model fluently_xl_final
```

The archived detector recorded 80/80 for single objects and 15/20 for two objects. The mean category accuracy is **0.875**. [GenEval protocol](../../../evaluation/geneval/README.md)
