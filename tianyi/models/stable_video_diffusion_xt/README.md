# Stable Video Diffusion XT

Animate one image on an A100 with the FP16 checkpoint, model CPU offload and a CPU generator. The pipeline receives the original RGB image and performs its own preprocessing. The archived run used 20 Euler steps, motion bucket 127 and noise augmentation 0.02. It produced 14 frames at 1024 × 576 and 7 fps, decoding 2 frames at a time. [Model release](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/tree/9e43909513c6714f1bc78bcb44d96e733cd242aa)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/stable_video_diffusion_xt/run.sh --image /workspace/tianyi/models/stable_video_diffusion_xt/bear.jpg --seed 42 --output /outputs/stable_video_diffusion_xt/bear.mp4
```

VBench uses the 15 fixture descriptions for scoring. Generation is conditioned only on the corresponding images. All 15 videos in `M001931-i2v-05` decoded successfully. Their ten-dimension mean was **0.8420481555038675**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model stable_video_diffusion_xt
```
