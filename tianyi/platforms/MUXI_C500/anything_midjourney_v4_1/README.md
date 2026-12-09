# Anything Midjourney v4.1 on MetaX C500

Anything Midjourney v4.1 is a Stable Diffusion checkpoint for stylized illustrations.
C500 uses the same weights and inference code as A100. Both use FP16,
512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/Joeythemonster/anything-midjourney-v-4-1/tree/30f10e5ddc00bd24fd939c0aee63f8ebf1be6a41)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/anything_midjourney_v4_1/run.sh \
  --prompt 'a stylized illustration of a lantern market at dusk' --seed 42 \
  --output /outputs/anything_midjourney_v4_1/market.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.61875** and A100 scored **0.64375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_midjourney_v4_1
```
