# HunyuanVideo 1.5 I2V 720p Q4_K_S on MLU590

[HunyuanVideo 1.5 I2V](https://huggingface.co/jayn7/HunyuanVideo-1.5_I2V_720p-GGUF)
animates a reference image from a text prompt. The first run downloads the Q4_K_S
transformer, SigLIP, two text encoders and the VAE from the
[shared configuration](../../../models/hunyuan_video15_720p_i2v_q4_k_s/config.json).

## Inference

The [A100 workflow](../../../models/hunyuan_video15_720p_i2v_q4_k_s/workflow.json)
uses 20 Euler steps, the simple scheduler, CFG 6 and shift 7. On MLU590 the
transformer uses flash attention. The output contains 121 frames at 1280 × 720 and 24 fps.

Example input · [bear.jpg](../../../models/hunyuan_video15_720p_i2v_q4_k_s/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/hunyuan_video15_720p_i2v_q4_k_s/run.sh \
  --image /workspace/tianyi/models/hunyuan_video15_720p_i2v_q4_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/hunyuan.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) pairs 15 reference images
with prompts and seeds 42–56, then averages ten scores.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model hunyuan_video15_720p_i2v_q4_k_s
```
