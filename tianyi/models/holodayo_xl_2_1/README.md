# Holodayo XL 2.1

Generate a prompt on one A100.

```sh
bash tianyi/models/holodayo_xl_2_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/holodayo_xl_2_1/bench.png
```

The launcher loads the complete SDXL component snapshot in FP16. It uses the author's Euler Ancestral scheduler with 28 steps, guidance 7 and a CPU random generator at 1024 × 1024. [Published checkpoint](https://huggingface.co/yodayo-ai/holodayo-xl-2.1/tree/c14002737ec878c59da83d5657060e0993dfdb24) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model holodayo_xl_2_1
```

The A100 run with these settings scored **0.8625** across the two GenEval categories. [GenEval protocol](../../../evaluation/geneval/README.md)
