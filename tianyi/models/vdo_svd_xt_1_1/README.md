# VDO Stable Video Diffusion XT 1.1

Animate one image on an A100 with the FP16 checkpoint, model CPU offload and a CPU generator. The runner resizes the RGB input with bicubic sampling and enables UNet forward chunking. The archived run used 25 Euler steps, motion bucket 127 and noise augmentation 0.02. It produced 25 frames at 1024 × 576 and 6 fps, decoding 8 frames at a time. [Model release](https://huggingface.co/vdo/stable-video-diffusion-img2vid-xt-1-1/tree/365cd94d4854b542059e410225a87dfe8dbcbcfb)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/vdo_svd_xt_1_1/run.sh --image /workspace/tianyi/models/vdo_svd_xt_1_1/bear.jpg --seed 42 --output /outputs/vdo_svd_xt_1_1/bear.mp4
```

VBench uses the 15 fixture descriptions for scoring. Generation is conditioned only on the corresponding images. All 15 videos in `M002164-i2v-03` decoded successfully. Their ten-dimension mean was **0.8221326321652971**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model vdo_svd_xt_1_1
```
