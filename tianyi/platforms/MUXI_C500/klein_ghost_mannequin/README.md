# FLUX.2 Klein Ghost Mannequin on MetaX C500

This adapter generates product photographs in a ghost-mannequin style with
FLUX.2 Klein Base 9B. The runner uses the same BF16 model, adapter weight 0.85,
1024 × 1024 resolution, 25 steps and guidance 3.0 as A100. Accept the base
model's terms on Hugging Face and set `HF_TOKEN` for the first download.
[Adapter](https://huggingface.co/nhathoangfoto/FLUX.2-klein-ghost-mannequin/tree/76c45c81ce3bedb4774e89cefd34fe3f96273b67) ·
[Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

```sh
bash tianyi/platforms/MUXI_C500/klein_ghost_mannequin/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluation](../../../../evaluation/geneval/) uses the 100
original prompts and seeds 42–141. Accepted scores were 0.8625 on C500 and
0.83125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model klein_ghost_mannequin
```
