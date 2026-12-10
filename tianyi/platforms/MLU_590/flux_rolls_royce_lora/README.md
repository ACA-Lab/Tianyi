# FLUX Rolls-Royce LoRA on MLU590

This [LoRA](https://huggingface.co/seawolf2357/flux-lora-car-rolls-royce/tree/d4b6281e28ce0655482d488b273ee513c1dcae8f) adapts FLUX.1-dev to Rolls-Royce images. The entry loads the adapter at weight 1.0 with BF16 and model CPU offload. It shares the A100 evaluation settings of 1024 × 1024 output, 28 steps and guidance 3.5.

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_rolls_royce_lora/run.sh --prompt 'A photo of a Rolls-Royce parked outside a hotel' --seed 42 --output /outputs/rolls-royce.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_rolls_royce_lora
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
