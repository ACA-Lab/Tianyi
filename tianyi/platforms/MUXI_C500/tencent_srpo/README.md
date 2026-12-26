# Tencent SRPO on MetaX C500

SRPO is a fine-tuned FLUX.1-dev transformer for text-to-image generation.
The shared loader uses the full SRPO transformer in BF16 and the CLIP,
T5 and VAE from FLUX.1-dev. Both platforms use model CPU offload and VAE
tiling, with 1024 × 1024 output, 50 flow-matching Euler steps, guidance
3.5 and a CPU noise generator.
[FLUX.1-dev base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
[Published checkpoint](https://huggingface.co/tencent/SRPO/tree/1fb5c8025b3b7627323571e38c93e2bbba597432)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/tencent_srpo/run.sh \
  --prompt 'a photograph of a stone bridge over a river at dusk' --seed 42 \
  --output /outputs/tencent_srpo/bridge.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.89375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tencent_srpo
```
