# FLUX Logo Design LoRA on MetaX C500

Logo Design is an adapter for generating logo-style images with FLUX.1-dev.
The shared launcher downloads the base and adapter on first use. It runs in
BF16 with model CPU offload, using 20 steps, 512 × 512 pixels, guidance 3.5
and a 256-token T5 limit. [LoRA weights](https://huggingface.co/prithivMLmods/Logo-Design-Flux-LoRA/tree/307814a5744708c566eb4f66cee10f7a7a5ed7dc)
· [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

Build the shared image from the repository root and select the render node
for your C500.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/prithiv_flux_logo_design/run.sh \
  --prompt 'a logo of a blue bird on a white background' --seed 42 --output /outputs/flux-logo.png
```

The evaluator uses the same frozen 100 prompts and seeds as A100 and scores
the images on CPU. [GenEval setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_logo_design
```
