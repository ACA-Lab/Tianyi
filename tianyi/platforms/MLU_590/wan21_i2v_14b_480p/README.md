# Wan2.1 I2V 14B 480P on MLU590

Wan2.1 animates a reference image from a text prompt. The 480P pipeline
preserves the input aspect ratio on a 16-pixel grid. A square image
produces an 81-frame, 624 × 624 clip at 16 fps.

## Inference

The first run downloads the [Wan-AI checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers/tree/b184e23a8a16b20f108f727c902e769e873ffc73).

Example input · [bear.jpg](../../../models/wan21_i2v_14b_480p/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_i2v_14b_480p/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_14b_480p/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_14b_480p/bear.mp4
```

Both platforms use [50 UniPC steps and guidance 5](../../../models/wan21_i2v_14b_480p/config.json).
The CPU encodes the first frame with the FP32 VAE and passes its feature
cache to the MLU. The MLU processes the remaining chunks, denoises the
latents and decodes the video. UniPC solves its 2 × 2 systems on CPU.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_14b_480p
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads 15 image
and prompt pairs and scores the clips on CPU. The mean across 10 dimensions
was **0.768083** on MLU590 and **0.767572** on A100.
