# Shakker FLUX Live 3D

Generate an image with the Live 3D LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. The VAE decoded in FP32. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-live-3D/tree/5f487d6ff68d6b94ff41a90ff5c6ab7fd5c4a66b) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_live_3d/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_live_3d/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 76/80 single-object and 14/20 two-object images, yielding mean category accuracy **0.825**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_live_3d
```
