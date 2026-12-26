# NCSN++ FFHQ 256 on MetaX C500

Google's NCSN++ generates 256 × 256 portraits from random noise. The C500 runner
uses the A100 sampler with the same FP32 weights, 2,000 Score SDE VE steps and
a seeded CPU generator for each image. The [published checkpoint](https://huggingface.co/google/ncsnpp-ffhq-256/tree/3a2a14b6226883d6ce5458738898d989dcc343eb)
downloads on first use.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.

```sh
bash tianyi/platforms/MUXI_C500/ncsnpp_ffhq_256/run.sh \
  --seed 42 --output-dir /outputs/ncsnpp_ffhq_256
```

## Evaluation

The evaluator generates 100 images with seeds 42–141. It computes full-sample
KID on CPU against [63 Wikimedia Commons portrait crops](../../../../evaluation/commons_event_portraits/README.md).
The archived KID was 0.050101 on C500 and 0.050098 on A100.

```sh
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500 --model ncsnpp_ffhq_256
```
