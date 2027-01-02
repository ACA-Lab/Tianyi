# KOALA 700M on MetaX C500

[KOALA 700M](https://huggingface.co/etri-vilab/koala-700m/tree/5e73a318a1ee1b97cc31fd50f09ac13e018c0b63)
is a text-to-image model with a distilled SDXL UNet. It uses the
[A100 configuration](../../../models/koala_700m/config.json) with FP16
weights, 50 Euler steps, guidance 7.5 and an empty negative prompt.
C500 runs the CLIP-G feed-forward projection, UNet time embeddings and
attention projections in fixed FP16 blocks.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The runner
downloads the checkpoint and generates a 512 × 512 image.

```sh
bash tianyi/platforms/MUXI_C500/koala_700m/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model koala_700m
```
