# Hergé Style on MetaX C500

Hergé Style is a Stable Diffusion checkpoint for ligne claire illustrations.
Both platforms use the published FP16 components, 512 × 512 output,
50 PNDM steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/sd-dreambooth-library/herge-style/tree/33888ec1b1cb44429533e2ce41a9c927c94dff20)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/herge_style/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/herge_style/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.74375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model herge_style
```
