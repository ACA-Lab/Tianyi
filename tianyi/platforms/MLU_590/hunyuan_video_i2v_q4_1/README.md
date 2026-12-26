# HunyuanVideo I2V Q4_1 on MLU590

[HunyuanVideo I2V](https://huggingface.co/city96/HunyuanVideo-I2V-gguf)
animates a reference image from a text prompt. The first run downloads the
Q4_1 transformer, encoders and VAE listed in the
[shared configuration](../../../models/hunyuan_video_i2v_q4_1/config.json).

## Inference

The workflow uses 20 steps at guidance 6. It writes a 720 × 720 video with
57 frames at 24 fps. The MLU uses flash attention for the HunyuanVideo
transformer and disables TF32 for matrix multiplications and convolutions.

Example input · [bear.jpg](../../../models/hunyuan_video_i2v_q4_1/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/hunyuan_video_i2v_q4_1/run.sh \
  --image /workspace/tianyi/models/hunyuan_video_i2v_q4_1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/hunyuan_video_i2v_q4_1/sample.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) pairs 15 reference
images with seeds 42–56. The mean across ten dimensions was **0.765262**
on MLU590 and **0.781409** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model hunyuan_video_i2v_q4_1
```
