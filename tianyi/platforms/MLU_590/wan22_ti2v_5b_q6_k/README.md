# Wan2.2 TI2V 5B Q6_K on MLU590

Wan2.2 TI2V 5B supports text and image conditioning. This
[workflow](../../../models/wan22_ti2v_5b_q6_k/workflow.json) uses a text prompt alone.
It runs 50 Euler steps with the simple schedule, CFG 5 and shift 5. The VAE
decodes the video in tiles to produce 121 frames at 1280 × 704 and 16 fps.

## Inference

With the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) built,
run from the repository root. The first run downloads the
[Q6_K checkpoint](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/tree/57437632ddd08bdcbd1508c866aa22e126ed51d2), UMT5 encoder and Wan2.2 VAE from Hugging Face.

```bash
tianyi/platforms/MLU_590/wan22_ti2v_5b_q6_k/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_ti2v_5b_q6_k.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts
and seeds (42–56) as A100. The mean over 16 dimensions was **0.675824** on
MLU590 and **0.673993** on A100.

MLU590 used TF32 for convolutions only. The A100 logs omit the TF32 flags,
so the comparison assumes the PyTorch 2.6.0 defaults.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_ti2v_5b_q6_k
```
