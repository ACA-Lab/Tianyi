# NCSN++ FFHQ 256 on MLU590

[NCSN++ FFHQ 256](https://huggingface.co/google/ncsnpp-ffhq-256/tree/3a2a14b6226883d6ce5458738898d989dcc343eb) generates 256 × 256 portraits from noise. The launcher downloads the pinned ScoreSDE VE checkpoint and uses FP32, 2,000 sampling steps and a CPU seed.

## Inference

```sh
tianyi/platforms/MLU_590/ncsnpp_ffhq_256/run.sh --seed 42 --output-dir /outputs/ffhq256
```

## Evaluation

```sh
python3 evaluation/commons_event_portraits/evaluate_MLU590.py --model ncsnpp_ffhq_256
```

Clean-FID extracts features for 100 generations and 63 fixed [Wikimedia portraits](../../../../evaluation/commons_event_portraits/README.md). Full-sample KID was 0.05009538 on MLU590 and 0.05009844 on A100.
