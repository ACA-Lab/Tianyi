# Furry Diffusion on MetaX C500

Furry Diffusion generates illustrated animal characters from text prompts.
Both platforms use the published FP16 checkpoint with 512 × 512 output,
50 PNDM steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/lunarfish/furrydiffusion/tree/6eea6ada0128435b19920022375336ec42804f0e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/furry_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/furry_diffusion/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.2875** and A100 scored **0.29375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model furry_diffusion
```
