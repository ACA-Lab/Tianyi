# VBVR-Wan2.2 on Ascend 910B

[VBVR-Wan2.2](https://huggingface.co/Video-Reason/VBVR-Wan2.2/tree/d98d411fd98e864f47101390c620fd4bf5c35f05) runs both experts in BF16 and the VAE in FP32. Diffusers rounds the 96-frame request to 97 frames at 1024 × 1024 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/vbvr_wan22/run.sh \
    --image /workspace/tianyi/models/vbvr_wan22/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.872430** on 910B and **0.889230** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model vbvr_wan22 --expected-frames 97
```
