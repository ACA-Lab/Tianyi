# Explicit Freedom WAI

```sh
tianyi/models/explicit_freedom_wai/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model explicit_freedom_wai
```

The A100 run used the published SDXL components in FP16, the checkpoint's Euler scheduler, 50 steps, guidance 7.5 and a seeded CPU generator. It generated 512 × 512 images. [Checkpoint](https://huggingface.co/stablediffusionapi/explicit-freedom-nsfw-wai/tree/caa0219ccc9dcbbcb63bc93539be28b6453a1ec6)

Run `M001945-t2i-28` scored **0.81875** on the first 100 GenEval prompts. It passed 79 of 80 single-object prompts and 13 of 20 two-object prompts. [GenEval protocol](../../../evaluation/geneval/README.md)
