# FLUX.1-dev SRPO on MetaX C500

This checkpoint replaces the FLUX.1-dev denoiser with rockerBOO's SRPO transformer. The shared A100 settings use FP16 inference, FP32 VAE decoding, 28 steps, guidance 3.5 and a seeded CPU generator to produce 1024 × 1024 images. C500 places the denoiser, both text encoders and VAE on one card. [Published SRPO checkpoint](https://huggingface.co/rockerBOO/flux.1-dev-SRPO/tree/7adc0b0d6cc5e11df02f18cb9f64e6fdd07e3bd8) · [FLUX.1-dev components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

```sh
tianyi/platforms/MUXI_C500/rockerboo_flux_srpo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) scores the same 100 prompts and seeds as A100 across the single-object and two-object categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rockerboo_flux_srpo
```
