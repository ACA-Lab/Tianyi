# CyberRealistic Pony V10 on MLU590

[CyberRealistic Pony](https://huggingface.co/cyberdelia/CyberRealisticPony/tree/bf85880a58614199d0391c93151211be2832bb8c) combines Pony Diffusion with CyberRealistic for photorealistic illustrations.
The first run downloads the V10 FP16 checkpoint with its built-in VAE and the SDXL base configuration from Hugging Face.

## Inference

The [Karras preset](../../../models/cyberrealistic_pony_v10_karras/config.json) uses DPM++ 2M, 30 steps and guidance 5 at 896 × 1152.
Run from the repository root.

```sh
bash tianyi/platforms/MLU_590/cyberrealistic_pony_v10_karras/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pony.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
Both platforms draw the initial noise with a CPU generator.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cyberrealistic_pony_v10_karras
```
