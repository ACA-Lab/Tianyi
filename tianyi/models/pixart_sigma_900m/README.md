# PixArt-Sigma 900M

The archived A100 run loaded the 900M transformer, T5 encoder and VAE in FP16. It generated 1024 × 1024 images with the released DPM-Solver multistep scheduler, 20 denoising steps, guidance scale 4.5 and a CUDA generator. [Model release](https://huggingface.co/dataautogpt3/PixArt-Sigma-900M/tree/5f5f6c8a07e357a9d5516daf555849257021e30b) · [Generation settings](config.json)

```bash
bash tianyi/models/pixart_sigma_900m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_900m/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.875**, with 80 of 80 single-object prompts and 15 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pixart_sigma_900m
```
