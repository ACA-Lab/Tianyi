# DateMix

The archived A100 run used the UNet and VAE from `DateMix.safetensors` with a separate CLIP encoder. It generated 512 × 512 images in FP16 with 50 DDIM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Hemlok/DateMix/tree/99635b6d35ce4c7f502bd6964cbdc0b142cac33a) · [Generation settings](config.json)

```bash
bash tianyi/models/datemix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/datemix/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.70625**, with 77 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model datemix
```
