# VDO Stable Video Diffusion XT 1.1 on MLU590

This FP16 model animates a still image on one MLU590. It uses the A100 settings with bicubic input resizing, 25 Euler steps, motion bucket 127 and noise augmentation 0.02. UNet forward chunking and eight-frame VAE decode chunks stay enabled. The output is 25 frames at 1024 × 576 and 6 fps. [Model release](https://huggingface.co/vdo/stable-video-diffusion-img2vid-xt-1-1/tree/365cd94d4854b542059e410225a87dfe8dbcbcfb)

Example input · [bear.jpg](../../../models/vdo_svd_xt_1_1/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/vdo_svd_xt_1_1/run.sh \
  --image /workspace/tianyi/models/vdo_svd_xt_1_1/bear.jpg --seed 42 \
  --output /outputs/vdo_svd_xt_1_1/bear.mp4
```

The evaluation command downloads the 15 VBench I2V conditions and scores the generated clips with the shared VBench runtime. The archived MLU590 score was **0.822287**. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model vdo_svd_xt_1_1
```
