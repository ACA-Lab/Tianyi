# SD VAE FT-MSE Original on MLU590

The FT-MSE autoencoder replaces the default Stable Diffusion 1.5 decoder.
GenEval measures how well images from the combined pipeline match the prompts.

## Inference

Run from the repository root. The first run downloads the SD 1.5 EMA-only checkpoint
and the [FT-MSE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/tree/629b3ad3030ce36e15e70c5db7d91df0d60c627f) from Hugging Face.
Both platforms use the [same configuration](../../../models/sd_vae_ft_mse_original/config.json)
for FP16 inference at 512 × 512 with 20 UniPC steps and guidance 7.0.
MLU590 uses a Philox approximation for the initial noise.

```bash
bash tianyi/platforms/MLU_590/sd_vae_ft_mse_original/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_vae_ft_mse_original/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd_vae_ft_mse_original
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
The CPU evaluator recorded 79/80 single-object and 5/20 two-object matches
on both platforms. The mean category accuracy was **0.61875**.
