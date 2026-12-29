# VDO Stable Video Diffusion XT 1.1 on Ascend 910B

[VDO Stable Video Diffusion XT 1.1](https://huggingface.co/vdo/stable-video-diffusion-img2vid-xt-1-1/tree/365cd94d4854b542059e410225a87dfe8dbcbcfb) generates 25 frames at 1024 × 576 and 6 fps from one image.

```sh
tianyi/platforms/Ascend_910B/vdo_svd_xt_1_1/run.sh \
  --image /workspace/tianyi/models/vdo_svd_xt_1_1/bear.jpg --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model vdo_svd_xt_1_1
```

The mean across ten [VBench I2V](../../../../evaluation/vbench_i2v/) dimensions was **0.823776** on 15 images (A100 **0.822133**).
