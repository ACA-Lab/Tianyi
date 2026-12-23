# Kohaku XL Delta

Kohaku XL Delta is an SDXL fine-tune for anime illustrations.

## Inference

The first run downloads the weights from Hugging Face.

```sh
bash tianyi/models/kohaku_xl_delta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_delta/bench.png
```

The launcher loads the complete SDXL component snapshot in FP16. It uses EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/KBlueLeaf/Kohaku-XL-Delta/tree/ba7c1aeabc3cc6b3b01fd9688d6554d5940c0854) · [Sampling parameters](config.json)

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 English prompts with seeds 42–594. The score is the mean accuracy across six categories.

```sh
python3 evaluation/geneval/evaluate.py --model kohaku_xl_delta --full
```
