# Texture Diffusion on MetaX C500

Texture Diffusion generates material textures from text prompts. Both platforms encode text on the CPU in FP16 and run the same FP16 diffusion and VAE weights on the GPU.
The defaults are 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/dream-textures/texture-diffusion/tree/981e240aab8807bbf8b04afdb7f5c3f893c22e43)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/texture_diffusion/run.sh \
  --prompt 'weathered sandstone texture' --seed 42 \
  --output /outputs/texture_diffusion/sandstone.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.5625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model texture_diffusion
```
