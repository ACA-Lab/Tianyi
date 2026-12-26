# Cosmos Predict2 2B Video2World on MLU590

[NVIDIA Cosmos Predict2](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World)
turns a still image and a text prompt into 93 frames at 1280 × 704 and 16 fps.
The text encoder, transformer and VAE run in BF16 on the MLU. Diffusers moves
each component back to host memory after use.

## Inference

Accept the model and [Cosmos Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail) terms, set `HF_TOKEN`. The first run
downloads the [pinned weights](config.json). Sampling uses 35 steps and
guidance 7.

Example input · [bench.jpg](../../../models/cosmos_predict2_2b_i2v/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/cosmos_predict2_2b_i2v/run.sh \
  --image /workspace/tianyi/models/cosmos_predict2_2b_i2v/bench.jpg \
  --prompt 'Camera slowly moves left.' \
  --seed 42 --output /outputs/cosmos.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model cosmos_predict2_2b_i2v
```

[VBench-I2V](../../../../evaluation/vbench_i2v) submits all 15 prompts with
seeds 42–56. The native guardrail refused prompt 014 on both platforms.
The scorer checks that refusal and averages ten dimension scores on the CPU
for videos 000–013.
