# HARDblend on MetaX C500

HARDblend is a merged Stable Diffusion checkpoint for text-to-image generation.
The C500 launcher shares the A100 inference code. Both platforms use
FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/theintuitiveye/HARDblend/tree/b06393eb67975446cfb26395fd1c4c6ee9b68ca4)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/hardblend/run.sh \
  --prompt 'a portrait of a hiker at sunrise' --seed 42 \
  --output /outputs/hardblend/portrait.png
```

Evaluate the same 100 prompts and seeds as A100. With the same GenEval
scorer, C500 scored **0.79375** and A100 scored **0.76875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hardblend
```
