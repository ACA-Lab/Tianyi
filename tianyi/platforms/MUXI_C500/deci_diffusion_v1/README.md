# DeciDiffusion v1.0 on MetaX C500

DeciDiffusion v1.0 is a text-to-image model with the author's compact UNet. C500 reuses the A100 inference pipeline, including the FP16 UNet and FP32 VAE decode.
Both platforms use 512 × 512 images, 50 DDIM steps, guidance 7.5, guidance rescale 0.7 and a CPU random generator.
[Published checkpoint](https://huggingface.co/Deci/DeciDiffusion-v1-0/tree/99d0c312e8e00e1bfb1aa89ad52b2a34f5829c2d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/deci_diffusion_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/deci_diffusion_v1/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.64375** and A100 scored **0.65**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model deci_diffusion_v1
```
