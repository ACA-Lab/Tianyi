# CharHelper

The archived A100 run used the released Diffusers UNet, CLIP encoder, tokenizer, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/ManglerFTW/CharHelper/tree/35574ea3389f983e6b6acb664171b70f389b065b) · [Generation settings](config.json)

```bash
bash tianyi/models/charhelper/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/charhelper/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.3125**, with 50 of 80 single-object prompts and 0 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model charhelper
```
