# SDXS 512 v0.9

The archived A100 run used the released one-step SDXS UNet, CLIP text encoder and tiny autoencoder in FP32. It generated 512 × 512 images with one PNDM step, trailing timestep spacing, guidance scale 0 and a seeded CUDA generator. [Model release](https://huggingface.co/IDKiro/sdxs-512-0.9/tree/c332f05f60eb4b453de513be52c2a18c48d8cfe6) · [Generation settings](config.json)

```bash
bash tianyi/models/sdxs_512_0_9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxs_512_0_9/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.61875**, with 75 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sdxs_512_0_9
```
