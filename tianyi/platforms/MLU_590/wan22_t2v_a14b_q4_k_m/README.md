# Wan2.2 T2V A14B Q4_K_M on MLU590

Wan2.2 A14B generates video from text with two quantized denoisers.
The [A100 workflow](../../../models/wan22_t2v_a14b_q4_k_m/workflow.json)
uses the high-noise model for the first ten Euler steps and the low-noise
model for the last ten. Both use the simple schedule, CFG 3.5 and shift 8.
ComfyUI writes 57 frames at 1280 × 704 and 16 fps.

## Inference

With the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) built,
run from the repository root. The first run downloads the
[checkpoints](https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/tree/73eafba53a1a8f29254e4c77f92e74ea27d7cd6f), UMT5 text encoder and Wan VAE from Hugging Face.

```bash
tianyi/platforms/MLU_590/wan22_t2v_a14b_q4_k_m/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b_q4_k_m.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts
and seeds (42–56) as A100. The mean over 16 dimensions was **0.662898** on
MLU590 and **0.657639** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_t2v_a14b_q4_k_m
```
