# ArtiWaifu Diffusion 1.0 on MLU590

[ArtiWaifu Diffusion 1.0](https://huggingface.co/Eugeoter/artiwaifu-diffusion-1.0/tree/1ac12923bda2291cfce023144efef23453cbeb96) is an SDXL checkpoint for anime illustrations. The launcher downloads the pinned components from Hugging Face. It shares the A100 sampling settings of FP16, 512 × 512 output, 50 Euler steps, guidance 7.5 and CPU-seeded noise. The SDXL pipeline decodes the final image with its FP32 VAE upcast.

## Inference

```sh
bash tianyi/platforms/MLU_590/artiwaifu_diffusion_1_0/run.sh --prompt 'an anime illustration of a flower market in spring' --seed 42 --output /outputs/market.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model artiwaifu_diffusion_1_0
```

The 100-prompt GenEval scores were 0.74375 on MLU590 and 0.73750 on A100.
