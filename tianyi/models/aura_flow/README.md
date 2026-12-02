# AuraFlow

Generate 512 × 512 images with the released text encoder, transformer and VAE. The A100 run used two-GPU component placement, 50 FlowMatch Euler steps at guidance scale 7.5, and a seeded CPU generator. By default the launcher places the transformer and VAE on GPU 0 and the text encoder on GPU 1. Set `GPU_ID=2,3` to select a different pair. The transformer ran in FP16 and the VAE decoded in FP32. [Model release](https://huggingface.co/fal/AuraFlow/tree/f16d500f22e8689f10581936c6a453d7c6fe646a) · [Generation settings](config.json)

```bash
bash tianyi/models/aura_flow/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/aura_flow/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.80625**, with 77 of 80 single-object prompts and 13 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model aura_flow
```
