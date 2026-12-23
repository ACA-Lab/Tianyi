# Kohaku XL Epsilon

Kohaku XL Epsilon is an SDXL checkpoint for anime illustrations.

## Inference

```sh
bash tianyi/models/kohaku_xl_epsilon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_epsilon/bench.png
```

The launcher downloads the complete SDXL component snapshot in FP16. It uses EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/KBlueLeaf/Kohaku-XL-Epsilon/tree/027c49d8639f637a6e5009ea975e046f58b3d8ff) · [Sampling parameters](config.json)

## Evaluation

Run all 553 [GenEval](../../../evaluation/geneval/README.md) prompts with CPU
seeds 42–594. The score averages accuracy over six categories.

```sh
python3 evaluation/geneval/evaluate.py --model kohaku_xl_epsilon --full
```
