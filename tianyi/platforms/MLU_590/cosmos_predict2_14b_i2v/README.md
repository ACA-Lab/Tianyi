# Cosmos Predict2 14B Video2World on MLU590

[NVIDIA Cosmos Predict2](https://huggingface.co/nvidia/Cosmos-Predict2-14B-Video2World)
animates a still image from a text prompt. The 14B model generates 93 frames
at 1280 × 704 and 16 fps. One transformer block at a time moves from host
memory to the MLU for BF16 inference.

## Inference

Accept the model and [Cosmos Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail)
terms, set `HF_TOKEN` and put the image in `outputs/`. The first run downloads
the [pinned weights](config.json). Sampling uses 35 steps and guidance 7.

```bash
bash tianyi/platforms/MLU_590/cosmos_predict2_14b_i2v/run.sh \
    --image /outputs/reference.jpg --prompt 'Camera slowly moves left.' \
    --seed 42 --output /outputs/cosmos.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model cosmos_predict2_14b_i2v
```

The A100 guardrail rejected prompt 014. This [VBench-I2V](../../../../evaluation/vbench_i2v)
subset runs prompts 000–013 with seeds 42–55 and the native guardrail enabled.
The CPU scorer checks all 93 frames and averages ten dimension scores across
the 14 videos.
