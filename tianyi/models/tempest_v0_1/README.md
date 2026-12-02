# Tempest v0.1

Generate a prompt on one A100.

```sh
bash tianyi/models/tempest_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/tempest_v0_1/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/dataautogpt3/TempestV0.1/tree/743c36cabec61910d62c25ad3b131c0f92ed8c47) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model tempest_v0_1
```

The archived detector recorded 78/80 for single objects and 14/20 for two objects. The mean category accuracy is **0.8375**. [GenEval protocol](../../../evaluation/geneval/README.md)
