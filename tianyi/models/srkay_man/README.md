# SRKay Man

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Xhaheen/srkay-man_6-1-2022/tree/2f850e80389cace4e47b94381be012c246c19429) · [Generation settings](config.json)

```bash
bash tianyi/models/srkay_man/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/srkay_man/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.51875**, with 63 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model srkay_man
```
