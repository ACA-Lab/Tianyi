# Anything Berry 30

```sh
tianyi/models/anything_berry_30/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model anything_berry_30
```

This entry loads the `anything-berry-30.ckpt` variant from Anything Mix. The archived GenEval run used one A100, 512 × 512 output, 50 DDIM steps, guidance 7.5 and CPU generators seeded from 42.

Run `M001399-t2i-03` scored **0.74375** on GenEval100, with 79 of 80 single-object prompts and 10 of 20 two-object prompts correct. [Author checkpoint](https://huggingface.co/NUROISEA/anything-mix/blob/51922d3ab66fa195877d4caba8a0bdcec955996a/anything-berry-30.ckpt) · [GenEval protocol](../../../evaluation/geneval/README.md)
