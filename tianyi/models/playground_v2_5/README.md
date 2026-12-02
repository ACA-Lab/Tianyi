# Playground v2.5

Generate a prompt on one A100.

```sh
bash tianyi/models/playground_v2_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/playground_v2_5/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EDMDPMSolverMultistepScheduler, 50 steps, guidance 3 and a CUDA random generator at 1024 × 1024. [Published checkpoint](https://huggingface.co/playgroundai/playground-v2.5-1024px-aesthetic/tree/1e032f13f2fe6db2dc49947dbdbd196e753de573) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model playground_v2_5
```

The archived detector recorded 77/80 for single objects and 13/20 for two objects. The mean category accuracy is **0.80625**. [GenEval protocol](../../../evaluation/geneval/README.md)
