# XLabs FLUX Realism LoRA

Generate a 512 × 512 image with a rank-16 Realism LoRA on FLUX.1-dev. One A100 runs the native XLabs sampler in BF16. The text and flow models move back to the CPU between stages. The first run fetches the FLUX backbone and autoencoder, the CLIP text encoder, Google's original T5 v1.1 XXL checkpoint and the LoRA. The T5 download alone is 44.5 GB. [Model](https://huggingface.co/XLabs-AI/flux-RealismLora/tree/1965e17d2e745fcbf8f4004bdbdf603421ef37a8) · [Native sampler](https://github.com/XLabs-AI/x-flux/tree/9d9a348afa7ef3d4e09a0a40c67a349af9e28a88) · [Sampling settings and model revisions](config.json)

```sh
bash tianyi/models/xlabs_flux_realism_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_realism_lora/bench.png
```

The archived run used 20 steps, guidance 4 and a CUDA noise generator. GenEval accepted 78/80 single-object images and 12/20 two-object images. Mean category accuracy was **0.7875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model xlabs_flux_realism_lora
```
