# SSD-1B

Generate a prompt on one A100.

```sh
bash tianyi/models/ssd_1b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ssd_1b/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 9 and a CUDA random generator at 1024 × 1024. [Published checkpoint](https://huggingface.co/segmind/SSD-1B/tree/60987f37e94cd59c36b1cba832b9f97b57395a10) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model ssd_1b
```

The archived detector recorded 79/80 for single objects and 13/20 for two objects. The mean category accuracy is **0.81875**. [GenEval protocol](../../../evaluation/geneval/README.md)
