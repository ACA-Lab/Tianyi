# Poolsuite Diffusion on MetaX C500

Poolsuite Diffusion is a Stable Diffusion checkpoint for retro poolside illustrations. C500 shares the A100 loader and uses the same published FP16 components.
Both platforms generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/prompthero/poolsuite-diffusion/tree/a4f4364c58fb60852c265a67b3f16786be86bed7)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/poolsuite_diffusion/run.sh \
  --prompt 'a retro travel poster with a swimming pool and palm trees' --seed 42 \
  --output /outputs/poolsuite_diffusion/pool.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.65625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model poolsuite_diffusion
```
