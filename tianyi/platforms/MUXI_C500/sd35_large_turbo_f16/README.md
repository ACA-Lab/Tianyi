# Stable Diffusion 3.5 Large Turbo F16 on MetaX C500

This text-to-image model uses the [city96 F16 GGUF](https://huggingface.co/city96/stable-diffusion-3.5-large-turbo-gguf)
to generate 1024 × 1024 images. This entry adapts the [shared workflow](../../../models/sd35_large_turbo_f16/workflow.json)
to run four Euler steps on the simple schedule with shift 3. ComfyUI uses
CFG 1 for Turbo's single conditional pass per step.

Build the [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned card's render node. Accept the
[SD3.5 Large terms](https://huggingface.co/stabilityai/stable-diffusion-3.5-large)
and set `HF_TOKEN` for CLIP-G and the VAE. The launcher also downloads
[CLIP-L and T5-XXL](https://huggingface.co/comfyanonymous/flux_text_encoders)
on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd35_large_turbo_f16/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. With the four-step workflow and CPU scoring,
both C500 and A100 scored **0.925** (80/80 single-object and 17/20
two-object images correct).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_turbo_f16
```
