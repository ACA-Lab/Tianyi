# FLUX Rolls-Royce LoRA

Generate images on one A100 in BF16 with model CPU offload. The archived settings used 1024 × 1024 pixels, 28 steps, guidance 3.5 and a CUDA generator. [Weights](https://huggingface.co/seawolf2357/flux-lora-car-rolls-royce/tree/d4b6281e28ce0655482d488b273ee513c1dcae8f) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_rolls_royce_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_rolls_royce_lora/bench.png
```

GenEval accepted 79/80 single-object and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.94375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_rolls_royce_lora
```
