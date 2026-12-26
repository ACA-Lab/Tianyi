# VOXO on MetaX C500

VOXO is a Stable Diffusion checkpoint for text-to-image generation. C500 shares the A100 pipeline and the published FP16 components.
Both platforms use 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/junjuice0/VOXO/tree/06d7ff684fb153a743891b8c5a3a8b8c77f4c15b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/voxo/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/voxo/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.79375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model voxo
```
