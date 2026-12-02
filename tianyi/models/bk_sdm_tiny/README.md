# BK-SDM-Tiny

The archived A100 run loaded the released compact UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's PNDM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/nota-ai/bk-sdm-tiny/tree/0364108e53b7f7f4d2585e817a0b7a83dc261cfa) · [Generation settings](config.json)

```bash
bash tianyi/models/bk_sdm_tiny/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bk_sdm_tiny/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.55**, with 68 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model bk_sdm_tiny
```
