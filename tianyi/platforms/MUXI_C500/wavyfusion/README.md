# WavyFusion on MetaX C500

WavyFusion is a fine-tuned Stable Diffusion model for text-to-image
generation. The C500 launcher shares the A100 inference code and uses
the same FP16 text encoder, U-Net and VAE. Both platforms use 512 × 512
output, 50 PNDM steps, guidance 7.5 and a CPU noise generator.
[Published checkpoint](https://huggingface.co/wavymulder/wavyfusion/tree/32abe8d6dd1f6eede50f76cbd9487037edbd7c08)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/wavyfusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/wavyfusion/bench.png
```

Evaluate the same 100 prompts and seeds as A100. Using the same
GenEval scorer, C500 scored **0.67500** and A100 scored **0.66875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wavyfusion
```
