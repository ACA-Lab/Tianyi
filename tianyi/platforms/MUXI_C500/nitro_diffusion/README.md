# Nitro Diffusion on MetaX C500

Nitro Diffusion is a Stable Diffusion checkpoint trained on three styles: archer, arcane and modern Disney. C500 shares the same published FP16 components and inference settings as A100.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/nitrosocke/Nitro-Diffusion/tree/a1989789e6ce4b4a7dc5c10e026581e8cf1d27d9)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/nitro_diffusion/run.sh \
  --prompt 'archer style, a detective walks down a busy street' --seed 42 \
  --output /outputs/nitro_diffusion/detective.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.6125** and A100 scored **0.6375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nitro_diffusion
```
