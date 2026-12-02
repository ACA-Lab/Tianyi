# AuraFlow v0.2

Generate 512 × 512 images with the released text encoder, transformer and VAE. The A100 run used model CPU offload, 20 FlowMatch Euler steps at guidance scale 3.5, and a seeded CPU generator. The transformer ran in FP16 and the VAE decoded in FP32. The frozen replay reproduced the SHA-256 of every one of the 100 archived images. [Model release](https://huggingface.co/fal/AuraFlow-v0.2/tree/ea13150f559b7f85d2c5959297f7de10325584b4) · [Generation settings](config.json)

```bash
bash tianyi/models/aura_flow_v0_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/aura_flow_v0_2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.81875**, with 75 of 80 single-object prompts and 14 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model aura_flow_v0_2
```
