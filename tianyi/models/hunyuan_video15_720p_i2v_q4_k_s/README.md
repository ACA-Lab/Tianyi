# HunyuanVideo 1.5 I2V 720p Q4_K_S

The ComfyUI workflow generates 121 frames at 1280 × 720 and 24 fps. It uses 20 Euler steps, the simple scheduler, shift 7, CFG 6 and tiled VAE decoding. The archived evaluation split 15 independent requests across four A100s, with one GPU per request. [Checkpoint](https://huggingface.co/jayn7/HunyuanVideo-1.5_I2V_720p-GGUF/tree/f672cf282319e1c5174da16041c3d97ab4262f2c) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/hunyuan_video15_720p_i2v_q4_k_s/run.sh --image /workspace/tianyi/models/hunyuan_video15_720p_i2v_q4_k_s/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/hunyuan.mp4
python3 evaluation/vbench_i2v/evaluate.py --model hunyuan_video15_720p_i2v_q4_k_s
```

Run `M000930-b2-vbench15-20261113` scored **0.7853856533359713** across the 10 VBench I2V dimensions. [Evaluation](../../../evaluation/vbench_i2v/README.md)
