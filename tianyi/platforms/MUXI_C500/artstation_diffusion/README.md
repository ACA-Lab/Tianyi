# Artstation Diffusion on MetaX C500

Artstation Diffusion is a Stable Diffusion checkpoint for generating
digital illustrations from text. The C500 launcher shares the A100
inference code and loads the checkpoint's text encoder, U-Net and VAE.
Both platforms generate 512 × 512 images in FP16 with 50 PNDM steps,
guidance 7.5 and a CPU generator. [Artstation Diffusion weights](https://huggingface.co/hakurei/artstation-diffusion/tree/0686c531f78cd67793ce766bcca4e9f13e798309)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/artstation_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/artstation_diffusion/bench.png
```

Evaluate the same 100 prompts and seeds used on A100. Using the same
GenEval scorer, C500 scored **0.50000** and A100 scored **0.50625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model artstation_diffusion
```
