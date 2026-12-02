# Anything v3.1

The archived A100 run loaded the release's UNet and text encoder in FP16, with FP32 VAE decoding. It generated 512 × 512 images with the recorded DDIM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Linaqruf/anything-v3-1/tree/907b769ec43b228c9943b4df5ea193d6e885f840) · [Generation settings](config.json)

```bash
bash tianyi/models/anything_v3_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_v3_1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.71875**, with 75 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model anything_v3_1
```
