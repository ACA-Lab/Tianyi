# ChilloutMix on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/emilianJR/chilloutmix_NiPrunedFp32Fix) and [A100 settings](../../../models/chilloutmix/config.json).

```bash
bash tianyi/platforms/Ascend_910B/chilloutmix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chilloutmix/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model chilloutmix
```
