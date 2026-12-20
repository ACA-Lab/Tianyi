# UnfilteredAI Gen v2.1 on MLU590

[UnfilteredAI Gen v2.1](https://huggingface.co/UnfilteredAI/NSFW-gen-v2.1/tree/6bbc1249ddd56ad06f729399b54f121c48311919) is an update to UnfilteredAI’s Gen v2 text-to-image checkpoint for SDXL. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline loads FP16 weights and follows the VAE’s built-in precision settings for decoding.

```bash
bash tianyi/platforms/MLU_590/unfilteredai_gen_v2_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/unfilteredai_gen_v2_1/bench.png
```

## GenEval

The [settings](../../../models/unfilteredai_gen_v2_1/config.json) match the A100 benchmark at 512 × 512 with 50 Euler ancestral steps, guidance 7.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.80000** on MLU590 and **0.80625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model unfilteredai_gen_v2_1
```
