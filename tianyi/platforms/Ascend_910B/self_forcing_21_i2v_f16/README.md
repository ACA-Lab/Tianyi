# Self-Forcing 2.1 I2V F16 on Ascend 910B

Generate 49 frames at 480 × 832 and 16 fps. The runner downloads the [F16 checkpoint](https://huggingface.co/Nichonauta/Self-Forcing2.1-I2V-1.3B-GGUF) and [Wan text encoder and VAE](https://modelscope.cn/models/Comfy-Org/Wan_2.1_ComfyUI_repackaged).

```bash
bash tianyi/platforms/Ascend_910B/self_forcing_21_i2v_f16/run.sh \
  --image /workspace/tianyi/models/self_forcing_21_i2v_f16/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/self_forcing.mp4
```

Score the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips across ten dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model self_forcing_21_i2v_f16
```
