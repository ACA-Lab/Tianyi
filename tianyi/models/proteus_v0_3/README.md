# Proteus v0.3

Generate a prompt on one A100.

```sh
bash tianyi/models/proteus_v0_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_3/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/dataautogpt3/ProteusV0.3/tree/915e423763ae349867d2f5b74a0ee750535e3fd2) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_v0_3
```

The archived detector recorded 80/80 for single objects and 13/20 for two objects. The mean category accuracy is **0.825**. [GenEval protocol](../../../evaluation/geneval/README.md)
