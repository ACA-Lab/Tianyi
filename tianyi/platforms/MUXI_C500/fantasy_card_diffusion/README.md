# Fantasy Card Diffusion on MetaX C500

Fantasy Card Diffusion is a Stable Diffusion model for generating
fantasy card illustrations. C500 and A100 use the same checkpoint and
inference code, with FP16, 512 × 512 output, 50 PNDM steps, guidance
7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/volrath50/fantasy-card-diffusion/tree/a55f183e9ac8dfefb6b98b4ea4d0c5e2ca04ed17)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/fantasy_card_diffusion/run.sh \
  --prompt 'Fantasy card art of a lighthouse on a cliff' --seed 42 \
  --output /outputs/fantasy_card_diffusion/lighthouse.png
```

Run the same 100 GenEval prompts and seeds as A100. Both platforms
scored **0.75**. [GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantasy_card_diffusion
```
