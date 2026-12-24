# Krea 2 Realism V2 on A100

[Realism V2](https://huggingface.co/RudySen/Krea2-realism-V2/tree/ad6f07e426303e7087d215362dbc057b0073dca3) is a LoKr adapter for [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7). Accept the base model terms and set `HF_TOKEN` before the first download.

## Inference

The loader merges the adapter into the transformer at strength 1.5. One A100 generates a 512 × 512 image in BF16 with eight FlowMatch Euler steps and guidance 0.

```bash
bash tianyi/models/krea_2_realism_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_realism_v2/bench.png
```

## GenEval

The evaluator uses the same adapter strength and sampling settings for the first 100 prompts, with CPU seeds 42–141.

```bash
python3 evaluation/geneval/evaluate.py --model krea_2_realism_v2
```
