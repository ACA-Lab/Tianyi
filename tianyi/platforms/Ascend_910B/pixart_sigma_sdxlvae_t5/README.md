# PixArt-Sigma SDXL-VAE T5 on Ascend 910B

Generate a 512 × 512 image in 50 steps. The runner downloads the [weights](<https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers>) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/pixart_sigma_sdxlvae_t5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_sdxlvae_t5/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pixart_sigma_sdxlvae_t5
```
