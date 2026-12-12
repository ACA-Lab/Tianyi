# Show-1 SR2 on MLU590

[SR2](https://huggingface.co/showlab/show-1-sr2/tree/2d1824a622b57748f8a75a3c5d4b111711036103) refines all 29 frames with latent diffusion. It uses 50 denoising steps at strength 0.8.
The [A100 settings](../../../models/show_1_sr1/config.json) run the full Show-1
cascade from a text prompt, including both super-resolution stages. The result
is a 576 × 320 video at 8 fps.

## Inference

Accept the [DeepFloyd IF-II-L terms](https://huggingface.co/DeepFloyd/IF-II-L-v1.0)
and set `HF_TOKEN` to a token with access. From the repository root, use the
[MLU590 image](../../../../dockerfiles/README.md#mlu590-images) to download the
five checkpoints and run them in FP16 on one card.

```bash
tianyi/platforms/MLU_590/show_1_sr2/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/show-1-sr2.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts
and seeds (42–56) as A100. Each clip has 29 frames. The three CLIP dimensions
run on MLU590 and the other 13 on CPU.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model show_1_sr2
```
