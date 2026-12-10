# Stable Diffusion Naruto on MetaX C500

Stable Diffusion Naruto is a text-to-image checkpoint trained on
Naruto-style illustrations. Both platforms use FP16, 512 × 512 output,
50 PNDM steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/lambda/sd-naruto-diffusers/tree/f78b56ea261be610c89058a59a3aa32dd29daac5)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd_naruto/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/sd_naruto/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.56875** and A100 scored **0.5625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_naruto
```
