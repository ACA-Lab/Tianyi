# NoobAI XL V-Pred 1.0

Generate a prompt on one A100.

```sh
bash tianyi/models/noobai_xl_vpred_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/noobai_xl_vpred_1_0/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/tree/66aa55e3469c27c29a89813cd35dd95fb7485fa1) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model noobai_xl_vpred_1_0
```

The archived detector recorded 1/80 for single objects and 0/20 for two objects. The mean category accuracy is **0.00625**. [GenEval protocol](../../../evaluation/geneval/README.md)
