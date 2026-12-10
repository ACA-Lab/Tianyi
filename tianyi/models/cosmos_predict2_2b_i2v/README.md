# Cosmos Predict2 2B Video2World

Example input · [bench.jpg](bench.jpg)

```sh
tianyi/models/cosmos_predict2_2b_i2v/run.sh --image /workspace/tianyi/models/cosmos_predict2_2b_i2v/bench.jpg --prompt "Camera slowly moves left." --output /outputs/cosmos.mp4
python3 -m evaluation.vbench_i2v.evaluate --model cosmos_predict2_2b_i2v --expected-frames 93
```

The archived run used one A100 with model CPU offload. It generated 93 frames at 1280 × 704 and 16 fps using 35 BF16 denoising steps and guidance scale 7. The launcher downloads the pinned checkpoint and guardrail assets. Accept the NVIDIA terms on Hugging Face and set `HF_TOKEN`. [Checkpoint](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World/tree/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18)

The native guardrail refused fixture 014 at seed 56. The 14 generated clips scored **0.8418106875114322** across ten VBench I2V dimensions. [VBench protocol](../../../evaluation/vbench_i2v/README.md)
