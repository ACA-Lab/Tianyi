# HunyuanVideo 1.5 I2V 720p Q4_K_S on MetaX C500

This HunyuanVideo 1.5 variant (M000930) animates a reference image using a Q4_K_S checkpoint. Both platforms generate 121 frames at 1280 × 720 and 24 fps with 20 Euler steps, the simple scheduler, shift 7 and CFG 6. The shared ComfyUI workflow uses tiled FP16 VAE decoding and encodes the result with H.264. [Checkpoint](https://huggingface.co/jayn7/HunyuanVideo-1.5_I2V_720p-GGUF/tree/f672cf282319e1c5174da16041c3d97ab4262f2c) · [Text encoders, image encoder and VAE](https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged/tree/1405a2b738c29b890cf6d03fc038d8d3e92eeed7)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).

Example input · [bear.jpg](../../../models/hunyuan_video15_720p_i2v_q4_k_s/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video15_720p_i2v_q4_k_s/run.sh \
  --image /workspace/tianyi/models/hunyuan_video15_720p_i2v_q4_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/hunyuan.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hunyuan_video15_720p_i2v_q4_k_s
```

The archived C500 run scored **0.785228** across the ten VBench-I2V dimensions on the 15 frozen condition images. [Evaluation](../../../../evaluation/vbench_i2v)
