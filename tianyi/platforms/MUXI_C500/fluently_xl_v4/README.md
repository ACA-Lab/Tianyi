# Fluently XL v4 on MetaX C500

Fluently XL v4 is an SDXL checkpoint for text-to-image generation.
C500 shares the A100 inference code and FP16 model parameters.
GenEval uses 512 × 512 output, 50 Euler ancestral steps, guidance 7.5
and a CPU generator.
[Published checkpoint](https://huggingface.co/fluently/Fluently-XL-v4/tree/aa3c0e2b0eee17d7f2dcfeac0098e63d7cc79403)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/fluently_xl_v4/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/fluently_xl_v4/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.8** and A100 scored **0.825**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fluently_xl_v4
```
