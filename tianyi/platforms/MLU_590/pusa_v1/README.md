# Pusa V1 on MLU590

[Pusa V1](https://huggingface.co/RaphaelLiu/PusaV1/tree/4a8240defdf358d3ac2c7c6a2bc9feb46ff7c516) animates a still image with [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4). The pipeline merges the LoRA at strength 1.4 and conditions frame zero on the resized input with a noise multiplier of 0.2.

## Inference

The first run downloads both checkpoints from Hugging Face. The MLU runs the denoiser in BF16 for 10 steps with guidance 3.0. The output has 49 frames at 256 × 256 and 25 fps.

Example input · [bear.jpg](../../../models/pusa_v1/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/pusa_v1/run.sh \
  --image /workspace/tianyi/models/pusa_v1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/pusa.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model pusa_v1
```

[VBench I2V](../../../../evaluation/vbench_i2v) uses the same 15 image and prompt pairs as A100, with seeds 42–56. The videos and ten scores go to `outputs/pusa_v1/vbench-i2v15-mlu590/`.
