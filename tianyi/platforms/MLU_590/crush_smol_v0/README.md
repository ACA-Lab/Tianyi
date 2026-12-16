# Crush Smol v0 on MLU590

[Crush Smol v0](https://huggingface.co/finetrainers/crush-smol-v0/tree/ac213ac5a4c3491f4b909e751d89a641eb9feed9)
replaces the CogVideoX-5B transformer with a fully fine-tuned checkpoint.
It generates 81 frames at 768 × 512 and 25 fps. The MLU runner uses
Transformers' T5 normalization and builds the rotary tables on CPU.

## Inference

Run from the repository root. The launcher downloads the transformer and
[CogVideoX components](https://huggingface.co/zai-org/CogVideoX-5b/tree/8fc5b281006c82b82d34fd2543d2f0ebb4e7e321).
Both platforms use [50 DDIM steps and guidance 6](../../../models/crush_smol_v0/config.json).
The active component runs in BF16 on the MLU.

```bash
bash tianyi/platforms/MLU_590/crush_smol_v0/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/crush_smol_v0/swimmer.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model crush_smol_v0
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores the 15
clips on CPU. The mean across 16 dimensions was **0.620729** on MLU590
and **0.620957** on A100.
