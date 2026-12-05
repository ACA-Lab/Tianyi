# Seawolf FLUX LoRA

```sh
tianyi/models/seawolf_flux_lora/run.sh --prompt 'a photo of a wooden bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model seawolf_flux_lora
```

The archived A100 run applied the author's LoRA to BF16 FLUX.1-dev with model CPU offload, 512 × 512 pixels, 20 steps and guidance 3.5. The LoRA repository is named `nsfw-detection`. The tested pipeline generates images and the metric measures prompt adherence. [Adapter](https://huggingface.co/seawolf2357/nsfw-detection/tree/968a2a3a0b085e622e1f40c786553bb42acc4c0f) · [GenEval protocol](../../../evaluation/geneval/README.md)

Run `M001795-t2i-20261106122335` scored **0.9375** across the first 100 GenEval prompts. It passed 78 of 80 single-object prompts and 18 of 20 two-object prompts.
