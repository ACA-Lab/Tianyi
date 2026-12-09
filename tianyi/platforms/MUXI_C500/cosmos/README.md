# Cosmos on MetaX C500

Cosmos is a Stable Diffusion checkpoint for text-to-image generation. C500 uses the A100 inference pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/carlosabadia/cosmos/tree/e711d7912a527aef2a41c1daebdd5e28efe41caf)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/cosmos/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/cosmos/sample.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.64375** and A100 scored **0.66875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cosmos
```
