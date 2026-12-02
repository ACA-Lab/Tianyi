# SomethingV2

The archived A100 run loaded the release's UNet and text encoder in FP16, with FP32 VAE decoding. It generated 512 × 512 images with the recorded DDIM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/NoCrypt/SomethingV2/tree/18bdd0f8bea13cc78d20d605ec423291057f1c1e) · [Generation settings](config.json)

```bash
bash tianyi/models/something_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/something_v2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.75**, with 76 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model something_v2
```
