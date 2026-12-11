# TencentARC Flux-Mini on MLU590

Flux-Mini uses a distilled 3.2B transformer with the FLUX.1-dev text encoders, scheduler and VAE. The shared MLU590 image downloads the pinned transformer and author code from Hugging Face and the base components from ModelScope. Both platforms use BF16 for the transformer and text encoders, FP32 VAE decoding, and 20 FlowMatch Euler steps with guidance 3.5 and CPU-seeded noise. [Checkpoint and settings](../../../models/tencent_flux_mini/config.json)

```sh
bash tianyi/platforms/MLU_590/tencent_flux_mini/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/tencent_flux_mini/bench.png
```

Both platforms scored **0.43125** on the 100-prompt GenEval subset. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model tencent_flux_mini
```
