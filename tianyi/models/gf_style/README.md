# Gf_style

Generate an image with Gf_style on one A100.

```bash
bash tianyi/models/gf_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/gf_style/bench.png
```

The A100 run used `Gf_style.safetensors`, 50 steps of `DDIMScheduler`, guidance scale 7.5 and a CPU random generator. The external MSE VAE is loaded in FP16 and then promoted to FP32 for decoding. The text encoder and U-Net stay in FP16. [External VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) · [Checkpoint](https://huggingface.co/xiaolxl/Gf_style/tree/328901ae1e717765bf944e547841e49931f71afc) · [Generation settings](config.json)

Run the complete 100-prompt evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model gf_style
```

The archived evaluation passed 77/80 single-object prompts and 9/20 two-object prompts. The mean category accuracy was **0.70625**. [GenEval protocol](../../../evaluation/geneval/README.md)
