# SDXL DPO Turbo

Generate a prompt on one A100.

```sh
bash tianyi/models/sdxl_dpo_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_dpo_turbo/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/thibaud/sdxl_dpo_turbo/tree/dc2cc23979a6bab82905ec6354fbd34aa82ad813) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_dpo_turbo
```

The archived detector recorded 78/80 for single objects and 13/20 for two objects. The mean category accuracy is **0.8125**. [GenEval protocol](../../../evaluation/geneval/README.md)
