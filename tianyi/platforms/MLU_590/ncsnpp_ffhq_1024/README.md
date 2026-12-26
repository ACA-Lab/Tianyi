# NCSN++ FFHQ 1024 on MLU590

NCSN++ generates unconditional 1024 × 1024 portraits. Inference uses the
published FP32 model, 2,000 ScoreSdeVe steps and a CPU-seeded generator.
[Checkpoint](https://huggingface.co/google/ncsnpp-ffhq-1024/tree/9f964ad575b55e4d29a4fa5fe6b6e6f51955a0f0)

## Inference

```sh
bash tianyi/platforms/MLU_590/ncsnpp_ffhq_1024/run.sh --seed 42 --output-dir /outputs/ffhq
```

## Evaluation

```sh
python3 evaluation/clean_fid/evaluate_MLU590.py --model ncsnpp_ffhq_1024
```

The evaluator runs Clean-FID and polynomial KID on 100 generated portraits
against the 96 fixed Wikimedia Commons crops.
[Reference portraits](../../../../evaluation/commons_portraits/README.md)
