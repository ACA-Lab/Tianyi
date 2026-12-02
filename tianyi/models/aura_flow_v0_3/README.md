# AuraFlow v0.3

Generate 768 × 768 images with the released text encoder, transformer and VAE. The A100 run used direct GPU placement, 20 FlowMatch Euler steps at guidance scale 3.5, and a seeded CUDA generator. The transformer ran in FP16 and the VAE decoded in FP32. The frozen replay reproduced the SHA-256 of every one of the 100 archived images. [Model release](https://huggingface.co/fal/AuraFlow-v0.3/tree/2cd8588f04c886002be4571697d84654a50e3af3) · [Generation settings](config.json)

```bash
bash tianyi/models/aura_flow_v0_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/aura_flow_v0_3/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.79375**, with 71 of 80 single-object prompts and 14 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model aura_flow_v0_3
```
