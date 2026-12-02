# SD VAE FT-MSE Original

The archived A100 run measured text-to-image generation with the SD1.5 EMA-only checkpoint and Stability AI's external MSE VAE. The VAE used the released FT-MSE architecture configuration. The pipeline ran in FP16 at 512 × 512 with 20 UniPC steps, guidance scale 7 and a CUDA generator. GenEval measures object agreement for this combined pipeline. [Model release](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/tree/629b3ad3030ce36e15e70c5db7d91df0d60c627f) · [Generation settings](config.json)

```bash
bash tianyi/models/sd_vae_ft_mse_original/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_vae_ft_mse_original/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.61875**, with 79 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sd_vae_ft_mse_original
```
