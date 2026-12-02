# NoobAI XL 1.1

Generate a prompt on one A100.

```sh
bash tianyi/models/noobai_xl_1_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/noobai_xl_1_1/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Laxhar/noobai-XL-1.1/tree/814a274af2b8097c0828819d561ec74c7d0c6cea) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model noobai_xl_1_1
```

The archived detector recorded 32/80 for single objects and 1/20 for two objects. The mean category accuracy is **0.225**. [GenEval protocol](../../../evaluation/geneval/README.md)
