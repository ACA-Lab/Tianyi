# Kohaku XL Delta

Generate a prompt on one A100.

```sh
bash tianyi/models/kohaku_xl_delta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_delta/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/KBlueLeaf/Kohaku-XL-Delta/tree/ba7c1aeabc3cc6b3b01fd9688d6554d5940c0854) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model kohaku_xl_delta
```

The archived detector recorded 29/80 for single objects and 1/20 for two objects. The mean category accuracy is **0.20625**. [GenEval protocol](../../../evaluation/geneval/README.md)
